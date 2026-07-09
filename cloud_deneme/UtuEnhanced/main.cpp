#include <iostream>
#include <iomanip>
#include <string>
#include <functional>
#include "Types.h"
#include "IoTSimulator.h"
#include "EventEngine.h"
#include "LumpedThermalModel.h"
#include "ODESolver.h"
#include "MapGenerator.h"
#include "GridReconstruction.h"
#include "AlarmEngine.h"
#include "ComplianceLogger.h"

// ---- Simulation parameters ----
constexpr double     DT          = 10.0;   // time step [seconds]
constexpr long long  SIM_STEPS   = 800;    // total steps (800 x 10s = 133 min)
constexpr long long  PRINT_EVERY = 25;     // print every N steps
constexpr double     FILL_LEVEL  = 0.8;    // storage fill ratio [0-1]

// ---- ASCII mini-map helper ----
static void printGrid(const std::vector<std::vector<double>>& grid, double avgTemp)
{
    const int N        = static_cast<int>(grid.size());
    const int dispRows = 5;
    const int dispCols = 10;
    const int rStep    = N / dispRows;
    const int cStep    = N / dispCols;
    std::cout << "    Grid (sampled " << dispRows << "x" << dispCols
              << ", avg=" << std::fixed << std::setprecision(2) << avgTemp << " C):\n    ";
    for (int j = 0; j < dispCols * 5 + 1; ++j) std::cout << '-';
    std::cout << '\n';
    for (int i = 0; i < dispRows; ++i) {
        std::cout << "    |";
        for (int j = 0; j < dispCols; ++j) {
            double v   = grid[i * rStep][j * cStep];
            double dev = v - avgTemp;
            char sym   = '.';
            if      (dev >  2.5) sym = 'H';
            else if (dev >  1.0) sym = '+';
            else if (dev < -2.5) sym = 'C';
            else if (dev < -1.0) sym = '-';
            std::cout << "  " << sym << "  ";
        }
        std::cout << "|\n";
    }
    std::cout << "    ";
    for (int j = 0; j < dispCols * 5 + 1; ++j) std::cout << '-';
    std::cout << "\n    Legend: H=hot(>+2.5C)  +=warm  .=ok  -=cool  C=cold(<-2.5C)\n";
}

static std::string alarmStr(AlarmLevel lvl)
{
    switch (lvl) {
        case AlarmLevel::NORMAL:   return "[NORMAL  ]";
        case AlarmLevel::WARNING:  return "[WARNING ]";
        case AlarmLevel::CRITICAL: return "[CRITICAL]";
    }
    return "[?]";
}

int main()
{
    // ---- Components ----
    IoTSimulator             iot(42);
    LumpedThermalModel       thermal;
    ODESolver                ode(ODESolver::Method::RK4);
    EventEngine              events;
    MapGenerator             mapGen;
    GridReconstructionEngine grid;
    IdealStateConfig         idealCfg;
    AlarmEngine              alarms(idealCfg);
    ComplianceLogger         logger("compliance_log.csv");

    // Configure thermal model fill level (80% loaded)
    thermal.setFillLevel(FILL_LEVEL);

    // ---- Initial state ----
    SystemState state{};
    state.temperature        = 5.0;
    state.humidity           = 50.0;
    state.doorOpen           = false;
    state.coolerActive       = true;
    state.powerOn            = true;
    state.coolerEffectiveness = 1.0;
    state.timestepIndex      = 0;
    state.impactG            = 0.0;

    std::cout << "\n";
    std::cout << "  *** Pharmaceutical Cold Storage Simulation (Enhanced) ***\n\n";
    std::cout << "  Steps      : " << SIM_STEPS << "   dt=" << DT << " s"
              << "   Total=" << std::fixed << std::setprecision(1)
              << (SIM_STEPS * DT / 60.0) << " min\n";
    std::cout << "  Ideal range: " << idealCfg.tempMin << "-" << idealCfg.tempMax
              << " C  |  RH " << idealCfg.humidityMin << "-" << idealCfg.humidityMax << "%\n";
    std::cout << "  Fill level : " << static_cast<int>(FILL_LEVEL * 100) << "%"
              << "  (thermal capacitance scaled accordingly)\n";
    std::cout << "  Solver     : RK4 + SOR Laplace (omega=1.7)\n\n";

    // ---- Main simulation loop ----
    for (long long step = 0; step < SIM_STEPS; ++step)
    {
        state.timestepIndex = step;

        // 1. IoT: produce sensor reading
        SensorReading reading = iot.nextReading(step, state.temperature, state.humidity);

        // 2. Update state from reading
        state.powerOn = reading.powerOn;
        state.impactG = std::max(0.0, reading.impactG); // negative = degradation signal

        // 3. Events: discrete events update thermal model and state flags
        events.process(reading.event, state, thermal);

        // 4. Apply gradual cooler degradation if signaled
        if (reading.impactG < 0.0) {
            double degradation = -reading.impactG; // 0.0 to 0.7
            thermal.setCoolerDegradation(degradation);
            state.coolerEffectiveness = thermal.coolerEffectiveness();
        } else {
            state.coolerEffectiveness = thermal.coolerEffectiveness();
        }

        // 5. ODE: advance temperature by one time-step (RK4)
        // Skip integration during power outage (no active cooling/heating control)
        if (!reading.sensorDropout) {
            auto deriv = [&](double T) { return thermal.computeDerivative(T); };
            state.temperature = ode.step(state.temperature, DT, deriv);
        }
        // During outage, temperature still drifts (passive — handled by derivative returning ambient drift)
        else {
            // Thermal model still advances (passive warming), we just have no sensor data
            auto deriv = [&](double T) { return thermal.computeDerivative(T); };
            state.temperature = ode.step(state.temperature, DT, deriv);
        }

        // 6. Humidity from sensor (first-order lag already computed in IoT)
        if (!reading.sensorDropout) {
            state.humidity = reading.humidity;
        }

        // 7. Zone map from updated physical state
        state.coolerActive = thermal.isCoolerRunning();
        ThermalMap tmap       = mapGen.generate(state);
        ExtendedThermalMap etmap = mapGen.generateExtended(state);

        // 8. 2D field reconstruction: Laplace/SOR on 20x20 grid
        grid.reconstruct(tmap);
        double gridAvg    = grid.averageTemperature();
        double gridMaxDev = grid.maxDeviationFromAverage();

        // 9. Alarm evaluation
        double impactG = (reading.impactG > 0.0) ? reading.impactG : 0.0;
        AlarmResult alarm = alarms.evaluate(state, gridAvg, gridMaxDev,
                                             impactG, reading.sensorDropout);

        // 10. Compliance logging (every step)
        logger.log(step, step * DT, state, alarm, alarm.mkt);

        // ---- Periodic console output ----
        bool isCritical = (alarm.level == AlarmLevel::CRITICAL);
        if (step % PRINT_EVERY == 0 || (isCritical && step % 5 == 0)) {
            double simMin = (step * DT) / 60.0;
            std::cout << "--- Step " << std::setw(4) << step
                      << "  t=" << std::fixed << std::setprecision(1)
                      << std::setw(7) << simMin << " min"
                      << "  " << alarmStr(alarm.level) << " ---\n";

            if (reading.sensorDropout) {
                std::cout << "  *** SENSOR DROPOUT — POWER OUTAGE ***\n";
            } else {
                std::cout << "  Temp     : " << std::fixed << std::setprecision(2)
                          << state.temperature << " C"
                          << "   (grid avg=" << gridAvg
                          << " C  maxDev=" << gridMaxDev << " C)\n";
            }

            if (alarm.mkt > 0.0) {
                std::cout << "  MKT      : " << std::setprecision(3) << alarm.mkt << " C"
                          << "   (GDP threshold: " << idealCfg.mktWarningThreshold << " C)\n";
            }
            if (alarm.exceedanceSteps > 0) {
                std::cout << "  Exceedance: " << alarm.exceedanceSteps
                          << " steps (" << alarm.exceedanceSteps * 10 / 60 << " min out-of-range)\n";
            }
            std::cout << "  Humidity : " << std::setprecision(1) << state.humidity << " %\n";
            std::cout << "  Door="    << (state.doorOpen      ? "OPEN  " : "CLOSED")
                      << "  Cooler="  << (state.coolerActive  ? "RUNNING" : "OFF    ")
                      << "  Power="   << (state.powerOn       ? "ON " : "OFF")
                      << "  CoolerEff=" << std::setprecision(0) << state.coolerEffectiveness * 100 << "%\n";
            std::cout << "  Zones A-D: "
                      << std::setprecision(2) << tmap.zoneTemps[0] << "  "
                      << tmap.zoneTemps[1] << "  "
                      << tmap.zoneTemps[2] << "  "
                      << tmap.zoneTemps[3] << " C\n";
            std::cout << "  DeadZones E/F: "
                      << etmap.zoneTemps[4] << " / " << etmap.zoneTemps[5] << " C\n";
            if (impactG > 0.0) {
                std::cout << "  Impact   : " << std::setprecision(1) << impactG << " g\n";
            }
            for (const auto& msg : alarm.messages)
                std::cout << "  >> " << msg << "\n";

            // Print grid every 5 print cycles
            if (step % (PRINT_EVERY * 5) == 0) {
                printGrid(grid.grid(), gridAvg);
            }
            std::cout << '\n';
        }
    }

    logger.writeSummary(SIM_STEPS, DT);

    std::cout << "\n";
    std::cout << "  *** Simulation complete (" << SIM_STEPS << " steps = "
              << std::fixed << std::setprecision(1) << SIM_STEPS * DT / 60.0
              << " min) ***\n\n";
    return 0;
}
