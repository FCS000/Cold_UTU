"""
Cold Chain — Simülasyon Pipeline (ML Entegre)
=============================================
Tamamen yazılımsal, donanım gerekmez.
Random veri üretir, ML anomali tespiti yapar, konsola yazar.

Çalıştır:
    python pipeline_sim.py

Model dosyaları (Colab'dan indirilmiş, aynı klasörde olmalı):
    model_anomaly_v2.txt
    deploy_config.json

Dosyalar yoksa sistem sadece kural tabanlı alarmla çalışır.
"""

import json
import time
import random
import logging
from datetime import datetime, timezone
from dataclasses import dataclass, asdict
from collections import deque

try:
    from influxdb_client import InfluxDBClient, Point, WritePrecision
    from influxdb_client.client.write_api import SYNCHRONOUS
    INFLUX_AVAILABLE = True
except ImportError:
    INFLUX_AVAILABLE = False

try:
    import lightgbm as lgb
    import numpy as np
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
#  AYARLAR
# ─────────────────────────────────────────────────────────────
CONFIG = {
    # Simülasyon
    "PUBLISH_INTERVAL_SEC":  2,
    "ANOMALY_PROBABILITY":   0.08,
    "DOOR_OPEN_PROBABILITY": 0.05,

    # Alarm eşikleri
    "TEMP_MIN":   2.0,
    "TEMP_MAX":   8.0,
    "HUM_MAX":   80.0,

    # InfluxDB (yoksa konsola yazar)
    "USE_INFLUX":   False,
    "INFLUX_URL":   "http://localhost:8086",
    "INFLUX_TOKEN": "your-token",
    "INFLUX_ORG":   "coldchain_org",
    "INFLUX_BUCKET":"coldchain",

    # ML model
    "MODEL_PATH":       "model_anomaly_v2.txt",
    "CONFIG_PATH":      "deploy_config.json",
    "ML_ROLLING_WINDOW": 30,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("coldchain")


# ─────────────────────────────────────────────────────────────
#  VERİ MODELLERİ
# ─────────────────────────────────────────────────────────────
@dataclass
class SensorReading:
    timestamp:   str
    sensor_id:   str
    location:    str
    temperature: float
    humidity:    float
    door_open:   bool
    battery_pct: int


@dataclass
class MLResult:
    anomaly_prob: float
    level:        str    # "OK" | "WARNING" | "ALARM"
    alarm:        bool
    rolling_mean: float
    rolling_std:  float
    lag1:         float
    trend_5:      float


# ─────────────────────────────────────────────────────────────
#  SENSÖR SİMÜLATÖRÜ
# ─────────────────────────────────────────────────────────────
class SensorSimulator:

    SENSORS = {
        "sensor_A1": {"location": "Zone-A Raf-1", "base_temp": 4.5, "base_hum": 58.0},
        "sensor_A2": {"location": "Zone-A Raf-2", "base_temp": 4.8, "base_hum": 60.0},
        "sensor_B1": {"location": "Zone-B Raf-1", "base_temp": 5.2, "base_hum": 62.0},
        "sensor_C1": {"location": "Zone-C Kapi",  "base_temp": 5.0, "base_hum": 65.0},
    }

    def __init__(self):
        self._battery = {sid: random.randint(75, 100) for sid in self.SENSORS}

    def read_all(self) -> list:
        return [self._read(sid, p) for sid, p in self.SENSORS.items()]

    def _read(self, sid, profile) -> SensorReading:
        if random.random() < CONFIG["ANOMALY_PROBABILITY"]:
            temp = profile["base_temp"] + random.uniform(4.0, 7.0)
        else:
            temp = profile["base_temp"] + random.uniform(-0.5, 0.5)

        hum  = profile["base_hum"] + random.uniform(-3.0, 3.0)
        door = random.random() < CONFIG["DOOR_OPEN_PROBABILITY"]
        self._battery[sid] = max(0, self._battery[sid] - random.randint(0, 1))

        return SensorReading(
            timestamp   = datetime.now(timezone.utc).isoformat(),
            sensor_id   = sid,
            location    = profile["location"],
            temperature = round(temp, 2),
            humidity    = round(hum, 2),
            door_open   = door,
            battery_pct = self._battery[sid],
        )


# ─────────────────────────────────────────────────────────────
#  KURAL TABANLI ALARM
# ─────────────────────────────────────────────────────────────
class AlarmEngine:

    def evaluate(self, r: SensorReading) -> list:
        msgs = []
        if r.temperature < CONFIG["TEMP_MIN"]:
            msgs.append(f"DÜŞÜK SICAKLIK {r.temperature}°C [{r.location}]")
        elif r.temperature > CONFIG["TEMP_MAX"]:
            msgs.append(f"YÜKSEK SICAKLIK {r.temperature}°C [{r.location}]")
        if r.humidity > CONFIG["HUM_MAX"]:
            msgs.append(f"YÜKSEK NEM {r.humidity:.1f}% [{r.location}]")
        if r.door_open:
            msgs.append(f"KAPI AÇIK [{r.location}]")
        if r.battery_pct < 20:
            msgs.append(f"DÜŞÜK BATARYA {r.battery_pct}% [{r.sensor_id}]")
        for m in msgs:
            log.warning(f"🚨 KURAL | {m}")
        return msgs


# ─────────────────────────────────────────────────────────────
#  ML ANOMALİ MOTORU
# ─────────────────────────────────────────────────────────────
class MLAnomalyDetector:

    def __init__(self):
        self._model    = None
        self._thr      = 0.906
        self._t_bufs: dict[str, deque] = {}
        self._h_bufs: dict[str, deque] = {}

        if not ML_AVAILABLE:
            log.warning("NumPy/LightGBM yok — ML devre dışı.")
            return

        try:
            self._model = lgb.Booster(model_file=CONFIG["MODEL_PATH"])
            cfg = json.load(open(CONFIG["CONFIG_PATH"]))
            self._thr = cfg.get("anomaly_threshold", 0.906)
            log.info(f"✓ ML modeli yüklendi | eşik={self._thr}")
        except Exception:
            log.warning(
                "Model dosyası bulunamadı (model_anomaly_v2.txt). "
                "Kural tabanlı alarm aktif."
            )

    def _bufs(self, sid):
        w = CONFIG["ML_ROLLING_WINDOW"]
        if sid not in self._t_bufs:
            self._t_bufs[sid] = deque(maxlen=w)
            self._h_bufs[sid] = deque(maxlen=w)
        return self._t_bufs[sid], self._h_bufs[sid]

    def update(self, r: SensorReading, hour: int, dow: int) -> MLResult:
        tb, hb = self._bufs(r.sensor_id)
        tb.append(r.temperature)
        hb.append(r.humidity)

        tl = list(tb); hl = list(hb)
        lag1  = tl[-2] if len(tl) >= 2 else r.temperature
        lag2  = tl[-3] if len(tl) >= 3 else r.temperature
        hlag1 = hl[-2] if len(hl) >= 2 else r.humidity
        trend = tl[-1] - tl[-5] if len(tl) >= 5 else 0.0

        arr  = np.array(tl) if ML_AVAILABLE else None
        rmean = float(arr.mean()) if arr is not None else r.temperature
        rstd  = float(arr.std())  if arr is not None and len(arr) > 1 else 0.0

        if self._model is not None and ML_AVAILABLE:
            hs = np.sin(2*np.pi*hour/24); hc = np.cos(2*np.pi*hour/24)
            ds = np.sin(2*np.pi*dow/7);   dc = np.cos(2*np.pi*dow/7)
            x  = np.array([[
                r.temperature, r.humidity,
                hs, hc, ds, dc,
                lag1, lag2, hlag1,
                rmean, rstd,
                8.0 - r.temperature,
                int(r.temperature > 8.0),
                int(r.temperature < 2.0),
                r.temperature * r.humidity / 100,
            ]], dtype=np.float32)
            prob  = float(self._model.predict(x)[0])
            alarm = prob > self._thr
        else:
            prob  = 1.0 if (r.temperature > CONFIG["TEMP_MAX"] or
                            r.temperature < CONFIG["TEMP_MIN"]) else 0.0
            alarm = prob > 0.5

        if alarm:
            level = "ALARM"
        elif (trend > 0.5 and r.temperature > 6.5) or \
              r.temperature > 7.0 or r.temperature < 3.0:
            level = "WARNING"
        else:
            level = "OK"

        return MLResult(
            anomaly_prob = round(prob, 4),
            level        = level,
            alarm        = alarm,
            rolling_mean = round(rmean, 2),
            rolling_std  = round(rstd, 3),
            lag1         = round(lag1, 2),
            trend_5      = round(trend, 3),
        )


# ─────────────────────────────────────────────────────────────
#  ÇIKTI YAZICI (konsol + opsiyonel InfluxDB)
# ─────────────────────────────────────────────────────────────
class OutputWriter:

    def __init__(self):
        self._db = None
        if CONFIG["USE_INFLUX"] and INFLUX_AVAILABLE:
            try:
                client = InfluxDBClient(
                    url   = CONFIG["INFLUX_URL"],
                    token = CONFIG["INFLUX_TOKEN"],
                    org   = CONFIG["INFLUX_ORG"],
                )
                self._db = client.write_api(write_options=SYNCHRONOUS)
                log.info("InfluxDB bağlantısı kuruldu.")
            except Exception as e:
                log.error(f"InfluxDB bağlanamadı: {e}")

    def write(self, r: SensorReading, rule_alarms: list, ml: MLResult):
        # Konsol çıktısı
        icons = {"OK": "✅", "WARNING": "⚠️ ", "ALARM": "🚨"}
        log.info(
            f"{icons.get(ml.level,'?')} [{ml.level:<7}] "
            f"{r.sensor_id} | {r.location} | "
            f"🌡 {r.temperature}°C | 💧 {r.humidity:.1f}% | "
            f"🚪 {'AÇK' if r.door_open else 'KPL'} | "
            f"ML={ml.anomaly_prob:.3f} | "
            f"trend={ml.trend_5:+.2f} | "
            f"🔋{r.battery_pct}%"
        )
        if ml.level == "WARNING":
            log.warning(
                f"⚠️  ERKEN UYARI | {r.sensor_id} | "
                f"{ml.lag1}°C → {r.temperature}°C "
                f"(trend={ml.trend_5:+.2f})"
            )

        # InfluxDB (isteğe bağlı)
        if self._db:
            point = (
                Point("sensor_reading")
                .tag("sensor_id", r.sensor_id)
                .tag("location",  r.location)
                .tag("ml_level",  ml.level)
                .field("temperature",  r.temperature)
                .field("humidity",     r.humidity)
                .field("door_open",    int(r.door_open))
                .field("battery_pct",  r.battery_pct)
                .field("ml_prob",      ml.anomaly_prob)
                .field("rolling_mean", ml.rolling_mean)
                .field("rolling_std",  ml.rolling_std)
                .field("trend_5",      ml.trend_5)
                .field("rule_alarms",  len(rule_alarms))
                .time(r.timestamp, WritePrecision.NANOSECONDS)
            )
            self._db.write(
                bucket = CONFIG["INFLUX_BUCKET"],
                org    = CONFIG["INFLUX_ORG"],
                record = point,
            )


# ─────────────────────────────────────────────────────────────
#  ANA DÖNGÜ
# ─────────────────────────────────────────────────────────────
def main():
    log.info("=" * 60)
    log.info("  Cold Chain Simülasyon Pipeline")
    log.info(f"  ML    : {'✓ Aktif' if ML_AVAILABLE else '✗ Yok (pip install lightgbm)'}")
    log.info(f"  Eşik  : {CONFIG['TEMP_MIN']}–{CONFIG['TEMP_MAX']}°C")
    log.info(f"  İnterval: {CONFIG['PUBLISH_INTERVAL_SEC']}s | Ctrl+C durdurur")
    log.info("=" * 60)

    sensor = SensorSimulator()
    rules  = AlarmEngine()
    ml     = MLAnomalyDetector()
    writer = OutputWriter()

    cycle = 0
    try:
        while True:
            cycle += 1
            log.info(f"── Döngü #{cycle} " + "─" * 42)
            for r in sensor.read_all():
                dt  = datetime.fromisoformat(
                    r.timestamp.replace("Z", "+00:00"))
                rule_alarms = rules.evaluate(r)
                ml_result   = ml.update(r, dt.hour, dt.weekday())
                writer.write(r, rule_alarms, ml_result)
            time.sleep(CONFIG["PUBLISH_INTERVAL_SEC"])

    except KeyboardInterrupt:
        log.info("\n⏹  Durduruldu.")


if __name__ == "__main__":
    main()
