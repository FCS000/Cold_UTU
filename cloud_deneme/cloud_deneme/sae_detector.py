"""
Cold Chain SAE - Sparse Autoencoder Anomaly Detection
Unsupervised - no labels needed.
High reconstruction error = anomaly.

Usage:
    python sae_detector.py     (train)
    import SAEDetector         (inference)
"""
import numpy as np
import json, os, time

try:
    import torch
    import torch.nn as nn
    TORCH_OK = True
except ImportError:
    TORCH_OK = False


class SparseAutoencoder(nn.Module):
    """
    Encoder: input(n) -> hidden(h) -> bottleneck(b)
    Decoder: bottleneck(b) -> hidden(h) -> output(n)

    Normal data  -> small reconstruction error
    Anomaly data -> large reconstruction error
    """
    def __init__(self, n, h=16, b=4):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(n, h), nn.ReLU(),
            nn.Linear(h, b), nn.Sigmoid(),
        )
        self.dec = nn.Sequential(
            nn.Linear(b, h), nn.ReLU(),
            nn.Linear(h, n),
        )

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def sae_loss(x, x_hat, z, rw=1.0, sw=0.1, rho=0.05):
    """
    Total loss = MSE reconstruction + KL sparsity penalty
    rho: target mean activation (0.05 = 5% active neurons)
    """
    recon   = nn.functional.mse_loss(x_hat, x)
    rho_hat = z.mean(0).clamp(1e-8, 1 - 1e-8)
    rho_t   = torch.full_like(rho_hat, rho)
    kl      = (rho_t * (rho_t / rho_hat).log() +
               (1 - rho_t) * ((1 - rho_t) / (1 - rho_hat)).log()).sum()
    return rw * recon + sw * kl


def train_sae(X, n, h=16, b=4, epochs=150, lr=1e-3,
              batch=512, patience=20):
    from torch.utils.data import DataLoader, TensorDataset
    dev   = torch.device("cpu")
    model = SparseAutoencoder(n, h, b).to(dev)
    opt   = torch.optim.Adam(model.parameters(), lr=lr)
    Xt    = torch.FloatTensor(X).to(dev)
    ld    = DataLoader(TensorDataset(Xt), batch, shuffle=True)

    best = float("inf"); wait = 0; best_st = None

    for ep in range(1, epochs + 1):
        model.train(); tot = 0
        for (xb,) in ld:
            opt.zero_grad()
            xh, z = model(xb)
            l = sae_loss(xb, xh, z)
            l.backward(); opt.step()
            tot += l.item() * len(xb)
        avg = tot / len(X)
        if ep % 30 == 0:
            print(f"  ep{ep:>4}  loss={avg:.6f}")
        if avg < best:
            best = avg; wait = 0
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                print(f"  Early stop at ep{ep}")
                break

    model.load_state_dict(best_st)
    print(f"  Best loss: {best:.6f}")
    return model


def compute_threshold(model, X, pct=95.0):
    model.eval()
    with torch.no_grad():
        Xt = torch.FloatTensor(X)
        xh, _ = model(Xt)
        err = ((Xt - xh) ** 2).mean(1).numpy()
    thr = float(np.percentile(err, pct))
    print(f"  Threshold (p{pct:.0f}): {thr:.6f}  "
          f"range=[{err.min():.4f}, {err.max():.4f}]")
    return thr


class SAEDetector:
    """
    Integrates with pipeline_sim.py.
    Computes reconstruction error for each reading.

    vs LightGBM:
    - LightGBM: catches known anomaly patterns (supervised)
    - SAE: catches ANY deviation from normal (unsupervised)
    """
    def __init__(self, model_path="checkpoints/sae_model.pt",
                 config_path="checkpoints/sae_config.json"):
        self._model = None
        self._ok    = TORCH_OK

        if not self._ok:
            return
        try:
            cfg = json.load(open(config_path))
            self._thr  = cfg["threshold"]
            self._mean = np.array(cfg["norm_mean"], dtype=np.float32)
            self._std  = np.array(cfg["norm_std"],  dtype=np.float32)

            ck = torch.load(model_path, map_location="cpu")
            self._model = SparseAutoencoder(ck["n"], ck["h"], ck["b"])
            self._model.load_state_dict(ck["state"])
            self._model.eval()
            print(f"[SAE] Loaded | threshold={self._thr:.4f}")
        except Exception as e:
            print(f"[SAE] Could not load ({e})")
            self._ok = False

    def score(self, temp, humidity, hour, dow):
        if not self._ok or self._model is None:
            return {"error": None, "alarm": False, "level": "N/A"}

        hs = np.sin(2 * np.pi * hour / 24)
        hc = np.cos(2 * np.pi * hour / 24)
        ds = np.sin(2 * np.pi * dow  / 7)
        dc = np.cos(2 * np.pi * dow  / 7)
        x  = (np.array([temp, humidity, hs, hc, ds, dc],
                        dtype=np.float32) - self._mean) / self._std
        xt = torch.FloatTensor(x).unsqueeze(0)

        with torch.no_grad():
            xh, _ = self._model(xt)
        err   = float(((xt - xh) ** 2).mean())
        alarm = err > self._thr
        ratio = err / self._thr

        level = ("SAE_ALARM"   if ratio > 3.0 else
                 "SAE_WARNING" if ratio > 1.5 else
                 "SAE_WATCH"   if ratio > 1.0 else "SAE_OK")

        return {"error": round(err, 5),
                "alarm": alarm,
                "level": level,
                "ratio": round(ratio, 2)}


if __name__ == "__main__":
    if not TORCH_OK:
        print("pip install torch --index-url https://download.pytorch.org/whl/cpu")
        raise SystemExit(1)

    DATA = "data/"
    if not os.path.exists(DATA + "X_train.npy"):
        print("Run generate_dataset_v2.py first.")
        raise SystemExit(1)

    print("=" * 52)
    print("  SAE Training")
    print("=" * 52)

    Xtr = np.load(DATA + "X_train.npy")
    Xvl = np.load(DATA + "X_val.npy")
    X   = np.concatenate([Xtr, Xvl])

    Xf   = X[:, -1, :6].astype(np.float32)
    eps  = X[:, -1, 2]
    mask = np.abs(eps) < 1.0
    Xn   = Xf[mask]
    print(f"  Normal: {len(Xn):,}  Total: {len(Xf):,}")

    mu = Xn.mean(0); sg = Xn.std(0) + 1e-8
    Xn_norm = (Xn - mu) / sg

    t0    = time.time()
    model = train_sae(Xn_norm, n=6, h=16, b=4,
                      epochs=150, lr=1e-3, batch=512, patience=20)
    thr   = compute_threshold(model, Xn_norm, pct=95.0)

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({"state": model.state_dict(), "n": 6, "h": 16, "b": 4},
               "checkpoints/sae_model.pt")
    json.dump({"threshold": thr, "norm_mean": mu.tolist(),
               "norm_std": sg.tolist()},
              open("checkpoints/sae_config.json", "w"), indent=2)

    print(f"  Saved: checkpoints/sae_model.pt")
    print(f"  Time: {time.time()-t0:.1f}s")
    print("=" * 52)
