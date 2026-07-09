"""
UTU ML Bridge
=============
UtuEnhanced (C++) compliance_log.csv ciktisini okur,
LightGBM + SAE anomali skorlari uretir,
sonuclari utu_anomaly_output.json dosyasina yazar.

Calistir:
    python utu_ml_bridge.py --csv compliance_log.csv
    python utu_ml_bridge.py --watch   # canli mod: CSV yazilirken okur

Mimari (PDF'teki UTU katman yapisi):
    Low-level  : UtuEnhanced C++ (ODE/RK4 fizik motoru) -> CSV
    Mid-level  : Bu script (ML katmani)
                   - LightGBM: anomali olasiligi (0-1)
                   - SAE: rekonstruksiyon hatasi (anomali skoru)
    High-level : React Dashboard (JSON'dan okur, gorsellestir)
"""

import json
import time
import math
import argparse
import logging
from collections import deque
from pathlib import Path
from datetime import datetime, timezone

try:
    import numpy as np
    import lightgbm as lgb
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("[WARN] lightgbm veya numpy yok. 'pip install lightgbm numpy'")

# SAE icin torch (opsiyonel)
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("utu_bridge")

# ─────────────────────────────────────────────────────────────
#  YAPILANDIRMA
# ─────────────────────────────────────────────────────────────
CONFIG = {
    "model_path":       "model_anomaly_v2.txt",
    "anomaly_threshold": 0.906,
    "rolling_window":   30,        # pipeline_sim.py ile ayni
    "output_json":      "utu_anomaly_output.json",
    "watch_interval":   2.0,       # saniye (--watch modunda)
    # Ideal range (UtuEnhanced IdealStateConfig ile ayni)
    "temp_min": 2.0,
    "temp_max": 8.0,
    "hum_min":  40.0,
    "hum_max":  60.0,
}

# ─────────────────────────────────────────────────────────────
#  SAE (Sparse Autoencoder) - opsiyonel torch
# ─────────────────────────────────────────────────────────────
class SAEDetector:
    """
    sae_detector.py'deki SAE mimarisini burada inline tanimliyoruz.
    Egitilmis checkpoint varsa yukler, yoksa naive rekonstruksiyon yapar.
    """
    INPUT_DIM = 5  # [temp, humidity, cooler_eff, mkt, exceedance_norm]

    def __init__(self, checkpoint_dir: Path):
        self.model = None
        if not TORCH_AVAILABLE:
            log.warning("PyTorch yok, SAE skoru devre disi.")
            return

        class SAE(nn.Module):
            def __init__(self, in_dim, hidden=16):
                super().__init__()
                self.enc = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU())
                self.dec = nn.Sequential(nn.Linear(hidden, in_dim))
            def forward(self, x):
                return self.dec(self.enc(x))

        self.sae = SAE(self.INPUT_DIM)

        # Checkpoint ara
        ckpt = checkpoint_dir / "sae_best.pt"
        if ckpt.exists():
            try:
                self.sae.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
                self.sae.eval()
                self.model = self.sae
                log.info(f"SAE checkpoint yuklendi: {ckpt}")
            except Exception as e:
                log.warning(f"SAE checkpoint yuklenemedi: {e}")
        else:
            log.warning(f"SAE checkpoint bulunamadi ({ckpt}), naive mod.")

    def score(self, temp, humidity, cooler_eff, mkt, exceedance_steps) -> float:
        """Rekonstruksiyon hatasi = anomali skoru (yuksek = anormal)"""
        # Normalize (kabaca)
        x_raw = [
            (temp - 5.0) / 3.0,
            (humidity - 50.0) / 15.0,
            cooler_eff,
            (mkt - 5.0) / 3.0,
            min(exceedance_steps / 180.0, 1.0),
        ]
        if self.model is not None and TORCH_AVAILABLE:
            x = torch.tensor([x_raw], dtype=torch.float32)
            with torch.no_grad():
                recon = self.model(x)
            mse = float(((x - recon) ** 2).mean())
            return round(mse, 5)
        else:
            # Naive: sadece sicaklik sapmasina gore skor
            dev = abs(temp - 5.0) / 3.0
            return round(min(dev ** 2 * 0.5, 1.0), 5)


# ─────────────────────────────────────────────────────────────
#  FEATURE ENGINEERING
#  CSV kolonlari -> LightGBM feature vektoru
#  (pipeline_sim.py MLAnomalyDetector.update() ile ayni siraya gore)
# ─────────────────────────────────────────────────────────────
class FeatureBuilder:
    """
    CSV'deki her satiri LightGBM'in beklettigi 15 feature'a donusturur.

    CSV kolonlari:
        step, sim_time_sec, temperature_C, humidity_pct,
        door_open, cooler_active, power_on, cooler_effectiveness,
        alarm_level, mkt_C, exceedance_steps, predictive_alert, alarm_messages

    LightGBM feature sirasi (pipeline_sim.py satir ~120):
        [0]  temperature
        [1]  humidity
        [2]  hour_sin
        [3]  hour_cos
        [4]  dow_sin
        [5]  dow_cos
        [6]  lag1 (T-1 sicaklik)
        [7]  lag2 (T-2 sicaklik)
        [8]  hlag1 (T-1 nem)
        [9]  rolling_mean
        [10] rolling_std
        [11] temp_margin (8 - temp)
        [12] is_over (temp > 8)
        [13] is_under (temp < 2)
        [14] temp_hum_interaction (temp * hum / 100)
    """

    FEATURE_NAMES = [
        "temperature", "humidity",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "lag1", "lag2", "hlag1",
        "rolling_mean", "rolling_std",
        "temp_margin", "is_over", "is_under",
        "temp_hum_interaction",
    ]

    def __init__(self, window: int = 30):
        self.window = window
        self.t_buf = deque(maxlen=window)  # sicaklik gecmisi
        self.h_buf = deque(maxlen=window)  # nem gecmisi
        # Sim baslangic saatini simule et (step 0 = gece 8)
        self.base_hour = 8
        self.base_dow  = 1  # Sali

    def build(self, row: dict) -> dict:
        """
        row: CSV'den parse edilmis dict
        Donus: {'features': [...], 'extra': {...}}
        """
        temp = float(row["temperature_C"])
        hum  = float(row["humidity_pct"])
        step = int(row["step"])

        # Simule saati hesapla (800 step = 133 dakika)
        sim_minutes = step * 10 / 60
        hour = (self.base_hour + sim_minutes / 60) % 24
        dow  = self.base_dow  # simuelasyonda gun degismiyor

        # Rolling buffer'a ekle
        self.t_buf.append(temp)
        self.h_buf.append(hum)

        tl = list(self.t_buf)
        hl = list(self.h_buf)

        lag1  = tl[-2] if len(tl) >= 2 else temp
        lag2  = tl[-3] if len(tl) >= 3 else temp
        hlag1 = hl[-2] if len(hl) >= 2 else hum

        rmean = sum(tl) / len(tl)
        rstd  = (sum((x - rmean)**2 for x in tl) / len(tl)) ** 0.5

        hs = math.sin(2 * math.pi * hour / 24)
        hc = math.cos(2 * math.pi * hour / 24)
        ds = math.sin(2 * math.pi * dow / 7)
        dc = math.cos(2 * math.pi * dow / 7)

        features = [
            temp, hum,
            hs, hc, ds, dc,
            lag1, lag2, hlag1,
            round(rmean, 4), round(rstd, 4),
            8.0 - temp,
            1.0 if temp > 8.0 else 0.0,
            1.0 if temp < 2.0 else 0.0,
            temp * hum / 100.0,
        ]

        return {
            "features": features,
            "extra": {
                "rolling_mean": round(rmean, 3),
                "rolling_std":  round(rstd, 4),
                "lag1":         round(lag1, 3),
                "trend_5":      round(tl[-1] - tl[-5], 3) if len(tl) >= 5 else 0.0,
                "sim_hour":     round(hour, 2),
            }
        }


# ─────────────────────────────────────────────────────────────
#  ML BRIDGE MOTORU
# ─────────────────────────────────────────────────────────────
class UTUMLBridge:

    def __init__(self, csv_path: Path, config: dict):
        self.csv_path  = csv_path
        self.cfg       = config
        self.fb        = FeatureBuilder(window=config["rolling_window"])
        self.lgb_model = None
        self.threshold = config["anomaly_threshold"]

        # SAE
        self.sae = SAEDetector(
            checkpoint_dir=Path("checkpoints")
        )

        # LightGBM
        if ML_AVAILABLE:
            mp = Path(config["model_path"])
            if mp.exists():
                try:
                    self.lgb_model = lgb.Booster(model_file=str(mp))
                    log.info(f"LightGBM modeli yuklendi: {mp}")
                except Exception as e:
                    log.warning(f"LightGBM yuklenemedi: {e}")
            else:
                log.warning(f"Model dosyasi yok: {mp} — rule-based fallback aktif")
        else:
            log.warning("lightgbm paketi eksik — rule-based mod")

    def _parse_csv(self) -> list[dict]:
        """CSV'yi oku, # ile baslayan yorum satirlarini atla."""
        rows = []
        with open(self.csv_path, "r", encoding="utf-8") as f:
            header = None
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split(",")
                if header is None:
                    header = parts
                    continue
                # alarm_messages icinde virgul olabilir -> son kolonu birlestir
                if len(parts) > len(header):
                    parts = parts[:len(header)-1] + [",".join(parts[len(header)-1:])]
                rows.append(dict(zip(header, parts)))
        return rows

    def _lgb_predict(self, features: list) -> float:
        if self.lgb_model is not None and ML_AVAILABLE:
            x = np.array([features], dtype=np.float32)
            return float(self.lgb_model.predict(x)[0])
        else:
            # Rule-based fallback
            temp = features[0]
            if temp > self.cfg["temp_max"] or temp < self.cfg["temp_min"]:
                return 1.0
            return 0.05

    def _level(self, prob: float, row: dict, extra: dict) -> str:
        temp  = float(row["temperature_C"])
        trend = extra.get("trend_5", 0.0)

        if prob >= self.threshold:
            return "ALARM"
        if (trend > 0.5 and temp > 6.5) or temp > 7.0 or temp < 3.0:
            return "WARNING"
        if prob > 0.5:
            return "WARNING"
        return "OK"

    def process_all(self) -> list[dict]:
        """Tum CSV satirlarini isle, anomali skorlari uret."""
        rows = self._parse_csv()
        if not rows:
            log.warning("CSV bos veya okunamadi.")
            return []

        results = []
        for row in rows:
            built = self.fb.build(row)
            prob  = self._lgb_predict(built["features"])
            extra = built["extra"]
            lv    = self._level(prob, row, extra)

            # SAE skoru
            sae_score = self.sae.score(
                temp=float(row["temperature_C"]),
                humidity=float(row["humidity_pct"]),
                cooler_eff=float(row.get("cooler_effectiveness", 1.0)),
                mkt=float(row.get("mkt_C", 0.0)),
                exceedance_steps=int(row.get("exceedance_steps", 0)),
            )

            # UTU alarm level (C++ tarafindan da uretilmis, ML ile zenginlestir)
            cpp_alarm = row.get("alarm_level", "NORMAL")

            # Kombine karar: C++ veya ML ALARM diyorsa ALARM
            combined = lv
            if cpp_alarm == "CRITICAL" and lv != "ALARM":
                combined = "ALARM"
            elif cpp_alarm == "WARNING" and lv == "OK":
                combined = "WARNING"

            results.append({
                "step":         int(row["step"]),
                "sim_time_sec": float(row["sim_time_sec"]),
                "temperature":  float(row["temperature_C"]),
                "humidity":     float(row["humidity_pct"]),
                "door_open":    row.get("door_open", "0") == "1",
                "cooler_active":row.get("cooler_active", "1") == "1",
                "power_on":     row.get("power_on", "1") == "1",
                "cooler_eff":   float(row.get("cooler_effectiveness", 1.0)),
                "mkt":          float(row.get("mkt_C", 0.0)),
                "exceedance":   int(row.get("exceedance_steps", 0)),
                # ML ciktilar
                "lgb_prob":     round(prob, 4),
                "lgb_level":    lv,
                "sae_score":    sae_score,
                "combined_level": combined,
                "cpp_alarm":    cpp_alarm,
                # Feature ozeti
                "rolling_mean": extra["rolling_mean"],
                "rolling_std":  extra["rolling_std"],
                "trend_5":      extra["trend_5"],
            })

        log.info(f"{len(results)} adim islendi.")
        return results

    def write_json(self, results: list[dict]):
        out = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_steps":  len(results),
            "model_used":   self.lgb_model is not None,
            "sae_used":     self.sae.model is not None,
            "threshold":    self.threshold,
            "summary": {
                "alarm_steps":    sum(1 for r in results if r["combined_level"] == "ALARM"),
                "warning_steps":  sum(1 for r in results if r["combined_level"] == "WARNING"),
                "ok_steps":       sum(1 for r in results if r["combined_level"] == "OK"),
                "max_lgb_prob":   round(max((r["lgb_prob"] for r in results), default=0), 4),
                "max_sae_score":  round(max((r["sae_score"] for r in results), default=0), 5),
                "max_temp":       round(max((r["temperature"] for r in results), default=0), 3),
                "min_temp":       round(min((r["temperature"] for r in results), default=0), 3),
            },
            "data": results,
        }
        out_path = Path(self.cfg["output_json"])
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        log.info(f"JSON yazildi: {out_path}")
        log.info(f"  ALARM:{out['summary']['alarm_steps']}  "
                 f"WARNING:{out['summary']['warning_steps']}  "
                 f"OK:{out['summary']['ok_steps']}")
        log.info(f"  max LGB prob: {out['summary']['max_lgb_prob']}  "
                 f"max SAE score: {out['summary']['max_sae_score']}")

    def watch(self):
        """
        C++ simuelasyonu hala yazarken canli okur.
        Her WATCH_INTERVAL saniyede bir CSV'yi yeniden isle.
        """
        log.info(f"Canli mod: {self.csv_path} izleniyor...")
        last_size = 0
        while True:
            try:
                size = self.csv_path.stat().st_size
                if size != last_size:
                    last_size = size
                    results = self.process_all()
                    if results:
                        self.write_json(results)
                time.sleep(self.cfg["watch_interval"])
            except KeyboardInterrupt:
                log.info("Canli mod durduruldu.")
                break
            except Exception as e:
                log.error(f"Watch hatasi: {e}")
                time.sleep(self.cfg["watch_interval"])


# ─────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="UTU ML Bridge")
    parser.add_argument(
        "--csv", default="compliance_log.csv",
        help="UtuEnhanced CSV ciktisi (varsayilan: compliance_log.csv)"
    )
    parser.add_argument(
        "--watch", action="store_true",
        help="Canli mod: CSV degistikce yeniden isle"
    )
    parser.add_argument(
        "--threshold", type=float, default=None,
        help="LightGBM anomali esigi (varsayilan: 0.906)"
    )
    parser.add_argument(
        "--model", default=None,
        help="LightGBM model dosya yolu (varsayilan: model_anomaly_v2.txt)"
    )
    args = parser.parse_args()

    cfg = dict(CONFIG)
    if args.threshold: cfg["anomaly_threshold"] = args.threshold
    if args.model:     cfg["model_path"] = args.model

    csv_path = Path(args.csv)
    if not csv_path.exists():
        log.error(f"CSV bulunamadi: {csv_path}")
        log.error("Once UtuEnhanced'i calistir: ./cold_storage_sim_enhanced")
        return

    bridge = UTUMLBridge(csv_path=csv_path, config=cfg)

    if args.watch:
        bridge.watch()
    else:
        results = bridge.process_all()
        bridge.write_json(results)
        log.info("Tamamlandi. Dashboard'u guncelle: utu_anomaly_output.json")


if __name__ == "__main__":
    main()
