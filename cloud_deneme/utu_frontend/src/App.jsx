import { useState, useEffect, useRef, useCallback } from "react";
import { LineChart, Line, AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer, ReferenceLine } from "recharts";

// ═══════════════════════════════════════════════════════════
//  UTU SIMULATION ENGINE (JavaScript port of UtuEnhanced C++)
//  Physics (Lumped ODE/RK4) + Grid (Laplace/SOR) + Alarms
// ═══════════════════════════════════════════════════════════

const GRID_SIZE = 20;
const R_GAS = 8.314;
const IDEAL = {
  tempMin: 2.0, tempMax: 8.0,
  humidityMin: 40.0, humidityMax: 60.0,
  hotspotDeviation: 3.0,
  mktActivationEnergy: 83144.0,
  mktWarningThreshold: 7.0,
  mktCriticalThreshold: 9.0,
  exceedanceWarningSteps: 30,
  exceedanceCriticalSteps: 180,
  impactWarningG: 2.0,
  impactCriticalG: 5.0,
};

// --- LumpedThermalModel ---
function createThermal() {
  return {
    ambientTemperature: 22.0,
    baseThermalCapacitance: 500000,
    fillLevel: 0.8,
    thermalResistance: 0.015,
    coolerPower: 2000,
    doorHeatLoad: 0,
    latentHeatLoad: 0,
    coolerEffectiveness: 1.0,
    thermostatActive: true,
    coolerRunning: true,
    powerOn: true,
    setpoint: 5.0,
    hysteresis: 0.5,
    doorOpenSteps: 0,
  };
}

function thermalCapacitance(t) {
  const base = t.baseThermalCapacitance;
  return base * (0.3 + 0.7 * t.fillLevel);
}

function computeDerivative(t, T) {
  if (!t.powerOn) {
    return (t.ambientTemperature - T) / (t.thermalResistance * thermalCapacitance(t) * 10);
  }
  // Thermostat hysteresis
  let cooling = 0;
  if (t.coolerRunning) {
    if (T <= t.setpoint - t.hysteresis) t.coolerRunning = false;
    else cooling = t.coolerPower * t.coolerEffectiveness;
  } else {
    if (T >= t.setpoint + t.hysteresis) t.coolerRunning = true;
    if (t.coolerRunning) cooling = t.coolerPower * t.coolerEffectiveness;
  }
  const qIn = (t.ambientTemperature - T) / t.thermalResistance + t.doorHeatLoad + t.latentHeatLoad;
  const C = thermalCapacitance(t);
  return (qIn - cooling) / C;
}

function rk4Step(t, T, dt) {
  const k1 = computeDerivative({ ...t }, T);
  const k2 = computeDerivative({ ...t }, T + 0.5 * dt * k1);
  const k3 = computeDerivative({ ...t }, T + 0.5 * dt * k2);
  const k4 = computeDerivative({ ...t }, T + dt * k3);
  return T + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
}

function applyEvent(t, event) {
  switch (event) {
    case "DoorOpen":   t.doorHeatLoad = 800; t.doorOpenSteps = 0; break;
    case "DoorClose":  t.doorHeatLoad = 0; break;
    case "CoolerOff":  t.coolerRunning = false; t.thermostatActive = false; break;
    case "CoolerOn":   t.thermostatActive = true; break;
    case "HumiditySpike": t.latentHeatLoad = 300; break;
    case "PowerOutage":   t.powerOn = false; t.coolerRunning = false; break;
    case "PowerRestored": t.powerOn = true; t.thermostatActive = true; break;
    default: break;
  }
}

// --- Zone temperatures ---
function generateZones(state, thermal) {
  const T = state.temperature;
  const eff = thermal.coolerEffectiveness;
  const door = state.doorOpen ? 1.0 : 0.0;
  const coolerBoost = thermal.coolerRunning ? 1.0 : 0.0;
  const zoneC = T - 1.5 * eff * coolerBoost + 0.3 * door;
  const zoneD = T - 1.0 * eff * coolerBoost + 0.2 * door;
  const zoneA = T + 0.8 + 1.2 * door;
  const zoneB = T + 0.4 + 0.6 * door;
  const zoneE = T + 1.8 + 0.5 * door; // dead zone
  const zoneF = T + 1.4 + 0.3 * door; // dead zone
  return [zoneA, zoneB, zoneC, zoneD, zoneE, zoneF];
}

// --- Laplace/SOR Grid Reconstruction ---
function reconstructGrid(zoneTemps) {
  const N = GRID_SIZE;
  const [tA, tB, tC, tD] = zoneTemps;
  const grid = Array.from({ length: N }, () => new Float64Array(N));
  // Boundary conditions
  for (let j = 0; j < N; j++) {
    const f = j / (N - 1);
    grid[0][j] = tA + (tB - tA) * f;
    grid[N - 1][j] = tC + (tD - tC) * f;
  }
  for (let i = 0; i < N; i++) {
    const f = i / (N - 1);
    grid[i][0] = tA + (tC - tA) * f;
    grid[i][N - 1] = tB + (tD - tB) * f;
  }
  const mean = (tA + tB + tC + tD) / 4;
  for (let i = 1; i < N - 1; i++)
    for (let j = 1; j < N - 1; j++)
      grid[i][j] = mean;
  // SOR iteration (omega=1.7)
  const omega = 1.7;
  for (let iter = 0; iter < 400; iter++) {
    let maxDelta = 0;
    for (let i = 1; i < N - 1; i++) {
      for (let j = 1; j < N - 1; j++) {
        const gs = 0.25 * (grid[i - 1][j] + grid[i + 1][j] + grid[i][j - 1] + grid[i][j + 1]);
        const delta = omega * (gs - grid[i][j]);
        if (Math.abs(delta) > maxDelta) maxDelta = Math.abs(delta);
        grid[i][j] += delta;
      }
    }
    if (maxDelta < 1e-4) break;
  }
  let sum = 0, max = -Infinity, min = Infinity;
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) {
      sum += grid[i][j];
      if (grid[i][j] > max) max = grid[i][j];
      if (grid[i][j] < min) min = grid[i][j];
    }
  const avg = sum / (N * N);
  return { grid, avg, maxDev: Math.max(Math.abs(max - avg), Math.abs(min - avg)), min, max };
}

// --- MKT ---
function computeMKT(history) {
  if (history.length < 12) return 0;
  const dHR = IDEAL.mktActivationEnergy / R_GAS;
  const sumExp = history.reduce((s, tc) => s + Math.exp(-dHR / (tc + 273.15)), 0);
  const avg = sumExp / history.length;
  if (avg <= 0) return 0;
  return -dHR / Math.log(avg) - 273.15;
}

// --- IoT Scenario Timeline (matching UtuEnhanced IoTSimulator.cpp) ---
function getScenarioEvent(step, prevStep, state) {
  const doorNow = step >= 100 && step < 160;
  const doorPrev = prevStep >= 100 && prevStep < 160;
  const coolerFailNow = step >= 300 && step < 450;
  const coolerFailPrev = prevStep >= 300 && prevStep < 450;
  const degradeNow = step >= 500 && step < 580;
  const degradePrev = prevStep >= 500 && prevStep < 580;
  const powerOutNow = step >= 700 && step < 760;
  const powerOutPrev = prevStep >= 700 && prevStep < 760;
  const humiditySpike = step >= 600 && step < 680;
  const impact = step >= 550 && step < 570 && step % 5 === 0;

  let event = "None";
  let impactG = 0;

  if (powerOutNow && !powerOutPrev) event = "PowerOutage";
  else if (!powerOutNow && powerOutPrev) event = "PowerRestored";
  else if (doorNow && !doorPrev) event = "DoorOpen";
  else if (!doorNow && doorPrev) event = "DoorClose";
  else if (coolerFailNow && !coolerFailPrev) event = "CoolerOff";
  else if (!coolerFailNow && coolerFailPrev && !degradeNow) event = "CoolerOn";
  else if (degradeNow && !degradePrev) event = "CoolerDegrading";
  else if (humiditySpike && step === 600) event = "HumiditySpike";
  else if (impact) { event = "Impact"; impactG = 2.5 + Math.random() * 4; }

  let coolerDegrade = 0;
  if (step >= 500 && step < 580) coolerDegrade = ((step - 500) / 80) * 0.7;

  let noiseTemp = (Math.random() - 0.5) * 0.1;
  let sensorDrift = step > 200 ? (step - 200) * 0.001 : 0;
  let sensorDropout = powerOutNow;

  return {
    event, impactG, coolerDegrade,
    noiseTemp: noiseTemp + sensorDrift,
    sensorDropout,
    doorOpen: doorNow,
    coolerFail: coolerFailNow,
    humiditySpike: humiditySpike ? 0.5 : 0,
  };
}

// ═══════════════════════════════════════════════════════════
//  REACT COMPONENTS
// ═══════════════════════════════════════════════════════════

const COLORS = {
  bg: "#0d0f14",
  surface: "#151820",
  surface2: "#1c2030",
  border: "#262c40",
  gold: "#c9a227",
  goldDim: "#8a6e1a",
  red: "#e05252",
  redDim: "#7a2020",
  green: "#4caf7d",
  greenDim: "#1e4a33",
  blue: "#4d8fd1",
  warn: "#e09952",
  warnDim: "#6b4015",
  text: "#e8eaf0",
  textDim: "#8090b0",
  textFaint: "#404860",
};

const css = `
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=Inter:wght@300;400;500;600&display=swap');
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: ${COLORS.bg}; color: ${COLORS.text}; font-family: 'Inter', sans-serif; }
  ::-webkit-scrollbar { width: 6px; } ::-webkit-scrollbar-track { background: ${COLORS.bg}; }
  ::-webkit-scrollbar-thumb { background: ${COLORS.border}; border-radius: 3px; }
`;

function Badge({ level }) {
  const cfg = {
    NORMAL:   { bg: COLORS.greenDim, color: COLORS.green,  label: "NORMAL" },
    WARNING:  { bg: COLORS.warnDim,  color: COLORS.warn,   label: "WARNING" },
    CRITICAL: { bg: COLORS.redDim,   color: COLORS.red,    label: "CRITICAL" },
  }[level] || { bg: COLORS.greenDim, color: COLORS.green, label: "NORMAL" };

  return (
    <span style={{
      background: cfg.bg, color: cfg.color,
      fontFamily: "'Space Mono', monospace", fontSize: 10, fontWeight: 700,
      padding: "3px 8px", borderRadius: 3, letterSpacing: 1,
      border: `1px solid ${cfg.color}44`,
    }}>{cfg.label}</span>
  );
}

function Gauge({ value, min, max, label, unit, level }) {
  const pct = Math.max(0, Math.min(1, (value - min) / (max - min)));
  const safeMin = (IDEAL.tempMin - min) / (max - min);
  const safeMax = (IDEAL.tempMax - min) / (max - min);
  const color = level === "CRITICAL" ? COLORS.red : level === "WARNING" ? COLORS.warn : COLORS.green;

  return (
    <div style={{ background: COLORS.surface2, borderRadius: 8, padding: "16px 20px", border: `1px solid ${COLORS.border}` }}>
      <div style={{ fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1, marginBottom: 8 }}>{label}</div>
      <div style={{ fontSize: 32, fontWeight: 600, color, fontFamily: "'Space Mono', monospace", lineHeight: 1 }}>
        {typeof value === "number" ? value.toFixed(1) : "--"}
        <span style={{ fontSize: 14, color: COLORS.textDim, marginLeft: 4 }}>{unit}</span>
      </div>
      <div style={{ marginTop: 12, position: "relative", height: 6, background: COLORS.bg, borderRadius: 3 }}>
        <div style={{
          position: "absolute", left: `${safeMin * 100}%`, width: `${(safeMax - safeMin) * 100}%`,
          height: "100%", background: COLORS.greenDim, borderRadius: 3,
        }} />
        <div style={{
          position: "absolute", left: `${pct * 100}%`, transform: "translateX(-50%)",
          width: 10, height: 10, borderRadius: "50%", background: color,
          top: -2, boxShadow: `0 0 8px ${color}88`,
        }} />
      </div>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 4, fontSize: 10, color: COLORS.textFaint, fontFamily: "'Space Mono', monospace" }}>
        <span>{min}°C</span><span>{max}°C</span>
      </div>
    </div>
  );
}

function GridHeatmap({ gridData }) {
  if (!gridData) return null;
  const { grid, min, max } = gridData;
  const N = GRID_SIZE;
  const range = max - min || 1;

  const cellSize = 14;
  const canvas = [];

  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const t = grid[i][j];
      const pct = (t - min) / range;
      // Color: cold(blue) -> ok(green) -> warm(yellow) -> hot(red)
      let r, g, b;
      if (pct < 0.25) { r = 40; g = 80 + pct * 200; b = 180; }
      else if (pct < 0.5) { r = 40 + (pct - 0.25) * 400; g = 180; b = 180 - (pct - 0.25) * 400; }
      else if (pct < 0.75) { r = 180; g = 180 - (pct - 0.5) * 400; b = 30; }
      else { r = 220; g = 50; b = 30; }

      canvas.push(
        <rect key={`${i}-${j}`}
          x={j * cellSize} y={i * cellSize}
          width={cellSize - 1} height={cellSize - 1}
          fill={`rgb(${Math.round(r)},${Math.round(g)},${Math.round(b)})`}
          opacity={0.85}
        />
      );
    }
  }

  const zones = [
    { label: "A\ndoor", x: 0, y: 0, w: N / 2, h: N / 2 },
    { label: "B", x: N / 2, y: 0, w: N / 2, h: N / 2 },
    { label: "C\ncool", x: 0, y: N / 2, w: N / 2, h: N / 2 },
    { label: "D", x: N / 2, y: N / 2, w: N / 2, h: N / 2 },
  ];

  return (
    <div style={{ background: COLORS.surface2, borderRadius: 8, padding: 16, border: `1px solid ${COLORS.border}` }}>
      <div style={{ fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1, marginBottom: 12 }}>
        LAPLACE / SOR THERMAL FIELD (20×20)
      </div>
      <svg width={N * cellSize} height={N * cellSize} style={{ borderRadius: 4, display: "block" }}>
        {canvas}
        {zones.map(z => (
          <rect key={z.label} x={z.x * cellSize} y={z.y * cellSize}
            width={z.w * cellSize} height={z.h * cellSize}
            fill="none" stroke="rgba(255,255,255,0.15)" strokeWidth={1} />
        ))}
        <text x={2} y={12} fill="rgba(255,255,255,0.5)" fontSize={9}>A</text>
        <text x={N / 2 * cellSize + 2} y={12} fill="rgba(255,255,255,0.5)" fontSize={9}>B</text>
        <text x={2} y={N / 2 * cellSize + 12} fill="rgba(255,255,255,0.5)" fontSize={9}>C</text>
        <text x={N / 2 * cellSize + 2} y={N / 2 * cellSize + 12} fill="rgba(255,255,255,0.5)" fontSize={9}>D</text>
      </svg>
      <div style={{ display: "flex", justifyContent: "space-between", marginTop: 8, fontSize: 10, color: COLORS.textDim, fontFamily: "'Space Mono', monospace" }}>
        <span>min {min.toFixed(1)}°C</span>
        <div style={{ display: "flex", gap: 2, alignItems: "center" }}>
          {["#2850b4", "#28b464", "#d4a020", "#dc3220"].map((c, i) => (
            <div key={i} style={{ width: 16, height: 6, background: c, borderRadius: 1 }} />
          ))}
        </div>
        <span>max {max.toFixed(1)}°C</span>
      </div>
    </div>
  );
}

function AlarmLog({ messages }) {
  return (
    <div style={{ background: COLORS.surface2, borderRadius: 8, border: `1px solid ${COLORS.border}`, overflow: "hidden" }}>
      <div style={{ padding: "12px 16px", borderBottom: `1px solid ${COLORS.border}`, fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1 }}>
        ALARM LOG
      </div>
      <div style={{ maxHeight: 180, overflowY: "auto", padding: "8px 0" }}>
        {messages.length === 0 ? (
          <div style={{ padding: "12px 16px", fontSize: 12, color: COLORS.textFaint }}>No active alarms</div>
        ) : messages.map((m, i) => {
          const isCrit = m.startsWith("CRITICAL");
          const isWarn = m.startsWith("WARNING") || m.startsWith("PREDICTIVE");
          const color = isCrit ? COLORS.red : isWarn ? COLORS.warn : COLORS.green;
          return (
            <div key={i} style={{
              padding: "6px 16px", fontSize: 11, color,
              fontFamily: "'Space Mono', monospace",
              borderLeft: `2px solid ${color}`,
              marginLeft: 8, marginBottom: 4,
              background: `${color}0a`,
            }}>
              {m}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function EventFeed({ events }) {
  return (
    <div style={{ background: COLORS.surface2, borderRadius: 8, border: `1px solid ${COLORS.border}`, overflow: "hidden" }}>
      <div style={{ padding: "12px 16px", borderBottom: `1px solid ${COLORS.border}`, fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1 }}>
        EVENT STREAM
      </div>
      <div style={{ maxHeight: 140, overflowY: "auto", padding: "8px 0" }}>
        {events.slice(-8).reverse().map((ev, i) => (
          <div key={i} style={{ padding: "4px 16px", display: "flex", gap: 12, fontSize: 11 }}>
            <span style={{ color: COLORS.textFaint, fontFamily: "'Space Mono', monospace", minWidth: 60 }}>
              t={ev.step * 10}s
            </span>
            <span style={{ color: COLORS.gold }}>{ev.event}</span>
          </div>
        ))}
        {events.length === 0 && <div style={{ padding: "12px 16px", fontSize: 12, color: COLORS.textFaint }}>Waiting for events…</div>}
      </div>
    </div>
  );
}

function SystemDiagram({ state, thermal }) {
  const cooler = thermal.coolerRunning;
  const door = state.doorOpen;
  const power = thermal.powerOn;

  const NodeBox = ({ x, y, w, h, label, sub, active, color }) => (
    <g>
      <rect x={x} y={y} width={w} height={h} rx={4}
        fill={active ? `${color}22` : `${COLORS.surface}88`}
        stroke={active ? color : COLORS.border} strokeWidth={active ? 1.5 : 1} />
      <text x={x + w / 2} y={y + h / 2 - 4} textAnchor="middle" fill={active ? color : COLORS.textFaint} fontSize={9} fontFamily="'Space Mono', monospace" fontWeight="700">{label}</text>
      {sub && <text x={x + w / 2} y={y + h / 2 + 8} textAnchor="middle" fill={COLORS.textDim} fontSize={8} fontFamily="Inter">{sub}</text>}
    </g>
  );

  const Arrow = ({ x1, y1, x2, y2, color, label }) => (
    <g>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={1.5} strokeDasharray="4,3" opacity={0.7} />
      {label && <text x={(x1 + x2) / 2} y={(y1 + y2) / 2 - 4} textAnchor="middle" fill={color} fontSize={8} fontFamily="'Space Mono', monospace">{label}</text>}
    </g>
  );

  return (
    <div style={{ background: COLORS.surface2, borderRadius: 8, padding: 16, border: `1px solid ${COLORS.border}` }}>
      <div style={{ fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1, marginBottom: 12 }}>
        SYSTEM ARCHITECTURE — PHYSICS + ML + CONTROL
      </div>
      <svg width="100%" viewBox="0 0 480 200" style={{ overflow: "visible" }}>
        {/* IoT Layer */}
        <NodeBox x={10} y={80} w={70} h={40} label="IoT DATA" sub="sensors" active={power} color={COLORS.blue} />
        <Arrow x1={80} y1={100} x2={120} y2={100} color={COLORS.blue} label="readings" />

        {/* Lumped Model */}
        <NodeBox x={120} y={60} w={80} h={80} label="LUMPED" sub="ODE/RK4 fast" active={power} color={COLORS.gold} />
        <Arrow x1={200} y1={80} x2={240} y2={60} color={COLORS.gold} label="predict" />
        <Arrow x1={200} y1={100} x2={240} y2={100} color={COLORS.gold} />
        <Arrow x1={200} y1={120} x2={240} y2={140} color={COLORS.gold} label="events" />

        {/* ML Block */}
        <NodeBox x={240} y={50} w={60} h={30} label="ML" sub="anomaly" active={true} color={COLORS.green} />
        {/* Event Model */}
        <NodeBox x={240} y={88} w={60} h={30} label="EVENT" sub="discrete" active={state.doorOpen || !thermal.coolerRunning} color={COLORS.warn} />
        {/* Grid Model */}
        <NodeBox x={240} y={126} w={60} h={30} label="GRID" sub="Laplace/SOR" active={true} color={COLORS.blue} />

        <Arrow x1={300} y1={65} x2={340} y2={90} color={COLORS.green} />
        <Arrow x1={300} y1={103} x2={340} y2={100} color={COLORS.warn} />
        <Arrow x1={300} y1={141} x2={340} y2={110} color={COLORS.blue} />

        {/* MAP */}
        <NodeBox x={340} y={75} w={60} h={50} label="MAP" sub="state map" active={true} color={COLORS.gold} />
        <Arrow x1={400} y1={100} x2={440} y2={100} color={COLORS.gold} />

        {/* Alarm */}
        <NodeBox x={440} y={60} w={36} h={30} label="ALARM" sub="" active={state.alarmLevel !== "NORMAL"} color={COLORS.red} />
        <NodeBox x={440} y={108} w={36} h={30} label="LOG" sub="" active={true} color={COLORS.textDim} />

        {/* Labels */}
        <text x={155} y={158} textAnchor="middle" fill={COLORS.textFaint} fontSize={8} fontFamily="'Space Mono', monospace">LOW LEVEL</text>
        <text x={270} y={175} textAnchor="middle" fill={COLORS.textFaint} fontSize={8} fontFamily="'Space Mono', monospace">MID LEVEL</text>
        <text x={370} y={145} textAnchor="middle" fill={COLORS.textFaint} fontSize={8} fontFamily="'Space Mono', monospace">HIGH LEVEL</text>

        {/* Status dots */}
        <circle cx={25} cy={25} r={4} fill={power ? COLORS.green : COLORS.red} />
        <text x={35} y={29} fill={power ? COLORS.green : COLORS.red} fontSize={9} fontFamily="Inter">{power ? "POWER ON" : "POWER OUT"}</text>
        <circle cx={110} cy={25} r={4} fill={cooler ? COLORS.green : COLORS.red} />
        <text x={120} y={29} fill={cooler ? COLORS.green : COLORS.red} fontSize={9} fontFamily="Inter">{cooler ? `COOLER ${Math.round(thermal.coolerEffectiveness * 100)}%` : "COOLER OFF"}</text>
        <circle cx={210} cy={25} r={4} fill={door ? COLORS.warn : COLORS.textFaint} />
        <text x={220} y={29} fill={door ? COLORS.warn : COLORS.textFaint} fontSize={9} fontFamily="Inter">{door ? "DOOR OPEN" : "DOOR CLOSED"}</text>
      </svg>
    </div>
  );
}

// ═══════════════════════════════════════════════════════════
//  MAIN DASHBOARD
// ═══════════════════════════════════════════════════════════
export default function UTUDashboard() {
  const [running, setRunning] = useState(false);
  const [step, setStep] = useState(0);
  const [speed, setSpeed] = useState(1);
  const [history, setHistory] = useState([]);
  const [alarmMessages, setAlarmMessages] = useState([]);
  const [eventLog, setEventLog] = useState([]);
  const [gridData, setGridData] = useState(null);
  const [mktHistory, setMktHistory] = useState([]);
  const [exceedanceSteps, setExceedanceSteps] = useState(0);

  const thermalRef = useRef(createThermal());
  const stateRef = useRef({
    temperature: 5.0, humidity: 50.0, doorOpen: false,
    coolerActive: true, powerOn: true, coolerEffectiveness: 1.0,
    impactG: 0, alarmLevel: "NORMAL",
  });
  const prevStepRef = useRef(-1);
  const mktHistRef = useRef([]);
  const exceedRef = useRef(0);
  const intervalRef = useRef(null);

  const simStep = useCallback(() => {
    const prevStep = prevStepRef.current;
    const curStep = prevStepRef.current + 1;
    if (curStep >= 800) { setRunning(false); return; }
    prevStepRef.current = curStep;

    const thermal = thermalRef.current;
    const state = stateRef.current;
    const scenario = getScenarioEvent(curStep, prevStep, state);

    // Apply events
    if (scenario.event !== "None") {
      applyEvent(thermal, scenario.event);
      setEventLog(l => [...l.slice(-50), { step: curStep, event: scenario.event }]);
    }

    // Apply cooler degradation
    if (scenario.coolerDegrade > 0) {
      thermal.coolerEffectiveness = Math.max(0.3, 1.0 - scenario.coolerDegrade);
    } else if (scenario.event === "PowerRestored" || (curStep >= 580 && curStep < 700)) {
      thermal.coolerEffectiveness = 1.0;
    }

    // ODE Step
    const DT = 10.0;
    const newTemp = rk4Step(thermal, state.temperature, DT);
    const newHumidity = scenario.humiditySpike > 0
      ? Math.min(75, state.humidity + 2)
      : Math.max(35, state.humidity + (50 - state.humidity) * 0.02 + scenario.noiseTemp * 2);

    state.temperature = newTemp + scenario.noiseTemp;
    state.humidity = newHumidity;
    state.doorOpen = scenario.doorOpen;
    state.coolerActive = thermal.coolerRunning;
    state.powerOn = thermal.powerOn;
    state.coolerEffectiveness = thermal.coolerEffectiveness;
    state.impactG = scenario.impactG;

    // Zone map + Grid reconstruction
    const zones = generateZones(state, thermal);
    const gd = reconstructGrid(zones.slice(0, 4));
    setGridData(gd);

    // MKT
    mktHistRef.current = [...mktHistRef.current.slice(-360), state.temperature];
    const mkt = computeMKT(mktHistRef.current);
    setMktHistory(h => [...h.slice(-120), { step: curStep, mkt }]);

    // Exceedance
    const outOfRange = state.temperature < IDEAL.tempMin || state.temperature > IDEAL.tempMax;
    if (outOfRange) exceedRef.current++;
    else exceedRef.current = 0;
    setExceedanceSteps(exceedRef.current);

    // Alarm evaluation
    const messages = [];
    let level = "NORMAL";
    if (scenario.sensorDropout) {
      messages.push("CRITICAL: sensor dropout — power outage detected");
      level = "CRITICAL";
    } else {
      if (mkt > IDEAL.mktCriticalThreshold) { messages.push(`CRITICAL: MKT=${mkt.toFixed(2)}°C exceeds GDP threshold`); level = "CRITICAL"; }
      else if (mkt > IDEAL.mktWarningThreshold) { messages.push(`WARNING: MKT=${mkt.toFixed(2)}°C above warning threshold`); if (level === "NORMAL") level = "WARNING"; }

      if (outOfRange) {
        const overshoot = Math.max(IDEAL.tempMin - state.temperature, state.temperature - IDEAL.tempMax);
        if (overshoot > 2) { messages.push(`CRITICAL: temp ${state.temperature.toFixed(2)}°C far outside [2,8]°C`); level = "CRITICAL"; }
        else { messages.push(`WARNING: temp ${state.temperature.toFixed(2)}°C outside safe range`); if (level === "NORMAL") level = "WARNING"; }
      }
      if (exceedRef.current >= IDEAL.exceedanceCriticalSteps) { messages.push(`CRITICAL: ${Math.round(exceedRef.current * 10 / 60)} min out-of-range`); level = "CRITICAL"; }
      else if (exceedRef.current >= IDEAL.exceedanceWarningSteps) { messages.push(`WARNING: ${Math.round(exceedRef.current * 10 / 60)} min out-of-range`); if (level === "NORMAL") level = "WARNING"; }

      if (!state.coolerActive) { messages.push("WARNING: cooler unit not active"); if (level === "NORMAL") level = "WARNING"; }
      else if (state.coolerEffectiveness < 0.7) { messages.push(`WARNING: cooler degraded to ${Math.round(state.coolerEffectiveness * 100)}%`); if (level === "NORMAL") level = "WARNING"; }

      if (scenario.impactG >= IDEAL.impactCriticalG) { messages.push(`CRITICAL: impact ${scenario.impactG.toFixed(1)}g`); level = "CRITICAL"; }
      else if (scenario.impactG >= IDEAL.impactWarningG) { messages.push(`WARNING: impact ${scenario.impactG.toFixed(1)}g`); if (level === "NORMAL") level = "WARNING"; }

      if (gd.maxDev > IDEAL.hotspotDeviation * 2) { messages.push(`CRITICAL: hotspot maxDev=${gd.maxDev.toFixed(2)}°C`); level = "CRITICAL"; }
      else if (gd.maxDev > IDEAL.hotspotDeviation) { messages.push(`WARNING: thermal hotspot maxDev=${gd.maxDev.toFixed(2)}°C`); if (level === "NORMAL") level = "WARNING"; }

      if (messages.length === 0) messages.push("NORMAL: all parameters within ideal state configuration");
    }

    state.alarmLevel = level;
    setAlarmMessages(messages);
    setStep(curStep);

    const dataPoint = {
      step: curStep, t: curStep * 10,
      temp: +state.temperature.toFixed(2),
      humidity: +state.humidity.toFixed(1),
      gridAvg: +gd.avg.toFixed(2),
      mkt: +mkt.toFixed(3),
      zone: [+zones[0].toFixed(2), +zones[1].toFixed(2), +zones[2].toFixed(2), +zones[3].toFixed(2)],
      alarm: level,
    };
    setHistory(h => [...h.slice(-200), dataPoint]);
  }, []);

  useEffect(() => {
    if (running) {
      const delay = Math.max(50, 400 / speed);
      intervalRef.current = setInterval(simStep, delay);
    } else {
      clearInterval(intervalRef.current);
    }
    return () => clearInterval(intervalRef.current);
  }, [running, speed, simStep]);

  const reset = () => {
    setRunning(false);
    clearInterval(intervalRef.current);
    thermalRef.current = createThermal();
    stateRef.current = {
      temperature: 5.0, humidity: 50.0, doorOpen: false,
      coolerActive: true, powerOn: true, coolerEffectiveness: 1.0,
      impactG: 0, alarmLevel: "NORMAL",
    };
    prevStepRef.current = -1;
    mktHistRef.current = [];
    exceedRef.current = 0;
    setStep(0); setHistory([]); setAlarmMessages([]);
    setEventLog([]); setGridData(null); setMktHistory([]);
    setExceedanceSteps(0);
  };

  const latest = history[history.length - 1];
  const state = stateRef.current;
  const thermal = thermalRef.current;
  const pct = Math.min(100, (step / 800 * 100)).toFixed(0);
  const alarmLevel = latest?.alarm || "NORMAL";
  const alarmColor = alarmLevel === "CRITICAL" ? COLORS.red : alarmLevel === "WARNING" ? COLORS.warn : COLORS.green;

  // Scenario labels
  const scenarios = [
    { from: 100, to: 160, label: "Door open" },
    { from: 300, to: 450, label: "Cooler failure" },
    { from: 500, to: 580, label: "Degradation" },
    { from: 550, to: 570, label: "Impact" },
    { from: 600, to: 680, label: "Humidity spike" },
    { from: 700, to: 760, label: "Power outage" },
  ];

  return (
    <div style={{ minHeight: "100vh", background: COLORS.bg, color: COLORS.text }}>
      <style>{css}</style>

      {/* Header */}
      <div style={{
        background: COLORS.surface, borderBottom: `1px solid ${COLORS.border}`,
        padding: "0 24px", display: "flex", alignItems: "center", height: 56,
        position: "sticky", top: 0, zIndex: 100,
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <svg width={28} height={28} viewBox="-12 -12 24 24">
            {[0,1,2,3,4,5,6,7].map(i => {
              const a = (i * Math.PI / 4);
              return <g key={i} transform={`rotate(${i*45})`}>
                <polygon points="0,-2 1.5,-9 -1.5,-9" fill={COLORS.gold} opacity={0.9} />
                <polygon points="0,-2 2.5,-9 -2.5,-9" fill={COLORS.goldDim} opacity={0.5} />
              </g>;
            })}
            <circle r={3} fill={COLORS.red} stroke={COLORS.gold} strokeWidth={1} />
          </svg>
          <span style={{ fontFamily: "'Space Mono', monospace", fontWeight: 700, fontSize: 18, color: COLORS.gold, letterSpacing: 2 }}>UTU</span>
          <span style={{ fontSize: 12, color: COLORS.textDim }}>Pharmaceutical Cold Chain · AI-Powered Digital Twin</span>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 16 }}>
          <Badge level={alarmLevel} />
          <span style={{ fontFamily: "'Space Mono', monospace", fontSize: 11, color: COLORS.textDim }}>
            STEP {step}/800 · {Math.round(step * 10 / 60)} min
          </span>
          <div style={{ width: 80, height: 4, background: COLORS.surface2, borderRadius: 2 }}>
            <div style={{ width: `${pct}%`, height: "100%", background: alarmColor, borderRadius: 2, transition: "width 0.2s" }} />
          </div>
        </div>
      </div>

      {/* Controls */}
      <div style={{
        background: COLORS.surface, borderBottom: `1px solid ${COLORS.border}`,
        padding: "10px 24px", display: "flex", gap: 12, alignItems: "center",
      }}>
        <button onClick={() => setRunning(r => !r)} style={{
          background: running ? COLORS.redDim : COLORS.greenDim,
          color: running ? COLORS.red : COLORS.green,
          border: `1px solid ${running ? COLORS.red : COLORS.green}`,
          padding: "6px 20px", borderRadius: 4, cursor: "pointer",
          fontFamily: "'Space Mono', monospace", fontSize: 11, fontWeight: 700, letterSpacing: 1,
        }}>
          {running ? "■ PAUSE" : "▶ RUN"}
        </button>
        <button onClick={reset} style={{
          background: "transparent", color: COLORS.textDim,
          border: `1px solid ${COLORS.border}`,
          padding: "6px 16px", borderRadius: 4, cursor: "pointer",
          fontFamily: "'Space Mono', monospace", fontSize: 11, letterSpacing: 1,
        }}>↺ RESET</button>

        <div style={{ display: "flex", alignItems: "center", gap: 8, marginLeft: 8 }}>
          <span style={{ fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace" }}>SPEED</span>
          {[1, 2, 4, 8].map(s => (
            <button key={s} onClick={() => setSpeed(s)} style={{
              background: speed === s ? COLORS.goldDim : "transparent",
              color: speed === s ? COLORS.gold : COLORS.textDim,
              border: `1px solid ${speed === s ? COLORS.gold : COLORS.border}`,
              padding: "4px 10px", borderRadius: 3, cursor: "pointer",
              fontFamily: "'Space Mono', monospace", fontSize: 10,
            }}>×{s}</button>
          ))}
        </div>

        <div style={{ marginLeft: "auto", display: "flex", gap: 16 }}>
          {scenarios.map(s => {
            const active = step >= s.from && step < s.to;
            return (
              <div key={s.label} style={{ display: "flex", alignItems: "center", gap: 4, fontSize: 10, color: active ? COLORS.warn : COLORS.textFaint, fontFamily: "'Space Mono', monospace" }}>
                <div style={{ width: 6, height: 6, borderRadius: "50%", background: active ? COLORS.warn : COLORS.textFaint }} />
                {s.label.toUpperCase()}
              </div>
            );
          })}
        </div>
      </div>

      {/* Main Grid */}
      <div style={{ padding: 20, display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 16 }}>
        {/* Row 1: Gauges */}
        <Gauge
          value={latest?.temp ?? 5.0} min={-2} max={15}
          label="ROOM TEMPERATURE" unit="°C"
          level={latest?.alarm || "NORMAL"}
        />
        <Gauge
          value={latest?.humidity ?? 50} min={20} max={80}
          label="RELATIVE HUMIDITY" unit="%"
          level={latest?.humidity > IDEAL.humidityMax || latest?.humidity < IDEAL.humidityMin ? "WARNING" : "NORMAL"}
        />
        <div style={{ background: COLORS.surface2, borderRadius: 8, padding: "16px 20px", border: `1px solid ${COLORS.border}` }}>
          <div style={{ fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1, marginBottom: 8 }}>MEAN KINETIC TEMP</div>
          <div style={{ fontSize: 32, fontWeight: 600, fontFamily: "'Space Mono', monospace", lineHeight: 1, color: latest?.mkt > IDEAL.mktCriticalThreshold ? COLORS.red : latest?.mkt > IDEAL.mktWarningThreshold ? COLORS.warn : COLORS.green }}>
            {latest?.mkt?.toFixed(3) ?? "--"}
            <span style={{ fontSize: 14, color: COLORS.textDim, marginLeft: 4 }}>°C</span>
          </div>
          <div style={{ marginTop: 10, fontSize: 11, color: COLORS.textDim }}>
            FDA/GDP Arrhenius · Ea={IDEAL.mktActivationEnergy / 1000}kJ/mol
          </div>
          <div style={{ marginTop: 4, display: "flex", gap: 12, fontSize: 10, fontFamily: "'Space Mono', monospace" }}>
            <span style={{ color: COLORS.warn }}>WARN &gt;{IDEAL.mktWarningThreshold}°C</span>
            <span style={{ color: COLORS.red }}>CRIT &gt;{IDEAL.mktCriticalThreshold}°C</span>
          </div>
        </div>

        {/* Row 2: Temp chart, Grid, System */}
        <div style={{ gridColumn: "span 2", background: COLORS.surface2, borderRadius: 8, padding: "16px", border: `1px solid ${COLORS.border}` }}>
          <div style={{ fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1, marginBottom: 12 }}>
            TEMPERATURE HISTORY — ROOM / GRID AVG / ZONES
          </div>
          <ResponsiveContainer width="100%" height={180}>
            <AreaChart data={history} margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
              <defs>
                <linearGradient id="tempGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor={COLORS.gold} stopOpacity={0.3} />
                  <stop offset="95%" stopColor={COLORS.gold} stopOpacity={0} />
                </linearGradient>
              </defs>
              <XAxis dataKey="step" tick={{ fontSize: 9, fill: COLORS.textFaint, fontFamily: "'Space Mono', monospace" }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 9, fill: COLORS.textFaint, fontFamily: "'Space Mono', monospace" }} tickLine={false} axisLine={false} domain={[0, 14]} />
              <Tooltip contentStyle={{ background: COLORS.surface, border: `1px solid ${COLORS.border}`, borderRadius: 6, fontSize: 11, fontFamily: "'Space Mono', monospace" }} itemStyle={{ color: COLORS.gold }} labelStyle={{ color: COLORS.textDim }} formatter={(v) => [`${v}°C`]} labelFormatter={(s) => `step ${s} · t=${s*10}s`} />
              <ReferenceLine y={IDEAL.tempMin} stroke={COLORS.green} strokeDasharray="4 4" strokeOpacity={0.5} />
              <ReferenceLine y={IDEAL.tempMax} stroke={COLORS.green} strokeDasharray="4 4" strokeOpacity={0.5} />
              <Area type="monotone" dataKey="temp" stroke={COLORS.gold} strokeWidth={2} fill="url(#tempGrad)" dot={false} name="Room" />
              <Line type="monotone" dataKey="gridAvg" stroke={COLORS.blue} strokeWidth={1.5} dot={false} strokeDasharray="4 2" name="Grid avg" />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        <GridHeatmap gridData={gridData} />

        {/* Row 3: System diagram, MKT chart, Status */}
        <div style={{ gridColumn: "span 2" }}>
          <SystemDiagram state={state} thermal={thermal} />
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          {/* Status cards */}
          {[
            { label: "COOLER", value: `${Math.round((state.coolerEffectiveness || 1) * 100)}%`, active: state.coolerActive, unit: "effectiveness" },
            { label: "POWER", value: state.powerOn ? "ON" : "OUT", active: state.powerOn, unit: "" },
            { label: "DOOR", value: state.doorOpen ? "OPEN" : "CLOSED", active: !state.doorOpen, unit: "" },
            { label: "EXCEEDANCE", value: `${Math.round(exceedanceSteps * 10 / 60)} min`, active: exceedanceSteps < IDEAL.exceedanceWarningSteps, unit: `(${exceedanceSteps} steps)` },
          ].map(s => (
            <div key={s.label} style={{
              background: COLORS.surface2, borderRadius: 6, padding: "10px 14px",
              border: `1px solid ${s.active ? COLORS.border : COLORS.redDim}`,
              display: "flex", alignItems: "center", justifyContent: "space-between",
            }}>
              <span style={{ fontSize: 10, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1 }}>{s.label}</span>
              <div style={{ textAlign: "right" }}>
                <div style={{ fontSize: 16, fontFamily: "'Space Mono', monospace", fontWeight: 700, color: s.active ? COLORS.green : COLORS.red }}>{s.value}</div>
                <div style={{ fontSize: 9, color: COLORS.textFaint }}>{s.unit}</div>
              </div>
            </div>
          ))}
        </div>

        {/* Row 4: Alarm log, Event feed, MKT chart */}
        <div style={{ gridColumn: "span 2" }}>
          <AlarmLog messages={alarmMessages} />
        </div>
        <EventFeed events={eventLog} />

        {/* Row 5: MKT chart full width */}
        <div style={{ gridColumn: "span 3", background: COLORS.surface2, borderRadius: 8, padding: 16, border: `1px solid ${COLORS.border}` }}>
          <div style={{ fontSize: 11, color: COLORS.textDim, fontFamily: "'Space Mono', monospace", letterSpacing: 1, marginBottom: 12 }}>
            MEAN KINETIC TEMPERATURE (MKT) TREND — FDA/GDP COMPLIANCE
          </div>
          <ResponsiveContainer width="100%" height={100}>
            <LineChart data={mktHistory} margin={{ top: 4, right: 4, bottom: 0, left: 0 }}>
              <XAxis dataKey="step" tick={{ fontSize: 9, fill: COLORS.textFaint, fontFamily: "'Space Mono', monospace" }} tickLine={false} axisLine={false} />
              <YAxis tick={{ fontSize: 9, fill: COLORS.textFaint, fontFamily: "'Space Mono', monospace" }} tickLine={false} axisLine={false} domain={[3, 12]} />
              <ReferenceLine y={IDEAL.mktWarningThreshold} stroke={COLORS.warn} strokeDasharray="4 4" label={{ value: "WARN", position: "right", fontSize: 9, fill: COLORS.warn }} />
              <ReferenceLine y={IDEAL.mktCriticalThreshold} stroke={COLORS.red} strokeDasharray="4 4" label={{ value: "CRIT", position: "right", fontSize: 9, fill: COLORS.red }} />
              <Tooltip contentStyle={{ background: COLORS.surface, border: `1px solid ${COLORS.border}`, borderRadius: 6, fontSize: 11 }} formatter={(v) => [`${v}°C`, "MKT"]} />
              <Line type="monotone" dataKey="mkt" stroke={COLORS.green} strokeWidth={2} dot={false} />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Footer info */}
        <div style={{ gridColumn: "span 3", padding: "8px 0 4px", borderTop: `1px solid ${COLORS.border}`, display: "flex", gap: 32, flexWrap: "wrap" }}>
          {[
            ["SOLVER", "RK4 + SOR Laplace (ω=1.7)"],
            ["GRID", "20×20 Dirichlet BCs"],
            ["PHYSICS", "Lumped ODE + Latent Heat + Thermostat"],
            ["ML LAYER", "Anomaly + Predictive Trend"],
            ["SCENARIO", "800 steps × 10s = 133 min"],
            ["STANDARD", "GDP/GMP · USP <1079> · ICH Q1A"],
          ].map(([k, v]) => (
            <div key={k}>
              <div style={{ fontSize: 9, color: COLORS.textFaint, fontFamily: "'Space Mono', monospace", letterSpacing: 1 }}>{k}</div>
              <div style={{ fontSize: 11, color: COLORS.textDim }}>{v}</div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
