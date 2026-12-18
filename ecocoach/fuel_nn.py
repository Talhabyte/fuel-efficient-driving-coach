"""MLP fuel estimator (proposal section 5.1): 6 -> 64 -> 32 -> 1, ReLU,
20 % dropout, Adam, MSE loss, early stopping. Plus a linear-regression baseline.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import config as C


class FuelMLP(nn.Module):
    def __init__(self, n_in: int = 6, hidden=C.NN_HIDDEN, dropout=C.NN_DROPOUT):
        super().__init__()
        layers, d = [], n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@dataclass
class FuelModel:
    """A trained MLP together with the scaling it expects."""
    features: list
    mean: np.ndarray
    std: np.ndarray
    net: FuelMLP

    def predict(self, X: np.ndarray, batch: int = 200_000) -> np.ndarray:
        self.net.eval()
        Xs = ((np.asarray(X, np.float32) - self.mean) / self.std).astype(np.float32)
        out = []
        with torch.no_grad():
            for i in range(0, len(Xs), batch):
                out.append(self.net(torch.from_numpy(Xs[i:i + batch])).numpy())
        y = np.concatenate(out) if out else np.zeros(0, np.float32)
        return np.clip(y, 0.0, None)   # fuel use cannot be negative

    def save(self, path: Path):
        torch.save(self.net.state_dict(), path.with_suffix(".pt"))
        path.with_suffix(".json").write_text(json.dumps({
            "features": self.features, "mean": self.mean.tolist(), "std": self.std.tolist(),
            "hidden": list(C.NN_HIDDEN), "dropout": C.NN_DROPOUT}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "FuelModel":
        meta = json.loads(path.with_suffix(".json").read_text())
        net = FuelMLP(len(meta["features"]), tuple(meta["hidden"]), meta["dropout"])
        net.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu"))
        net.eval()
        return cls(meta["features"], np.array(meta["mean"], np.float32),
                   np.array(meta["std"], np.float32), net)


def train_fuel_mlp(Xtr, ytr, Xva, yva, features, log=print, seed=C.SEED,
                   lr=C.NN_LR, batch=C.NN_BATCH, patience=C.NN_PATIENCE):
    """Adam + MSE with early stopping on the validation cars."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    mean = Xtr.mean(0).astype(np.float32)
    std = (Xtr.std(0) + 1e-6).astype(np.float32)
    xt = torch.from_numpy(((Xtr - mean) / std).astype(np.float32))
    yt = torch.from_numpy(ytr.astype(np.float32))
    xv = torch.from_numpy(((Xva - mean) / std).astype(np.float32))
    yv = torch.from_numpy(yva.astype(np.float32))

    net = FuelMLP(len(features))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.MSELoss()
    best, best_state, bad = np.inf, None, 0
    history = []
    n = len(xt)
    for ep in range(1, C.NN_MAX_EPOCHS + 1):
        t0 = time.time()
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(net(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        net.eval()
        with torch.no_grad():
            vl = float(loss_fn(net(xv), yv))
        sched.step(vl)
        history.append({"epoch": ep, "train_mse": tot / n, "val_mse": vl})
        log(f"    epoch {ep:2d}  train MSE {tot/n:.4f}  val MSE {vl:.4f}  ({time.time()-t0:.1f}s)")
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"    early stop at epoch {ep} (best val MSE {best:.4f})")
                break
    net.load_state_dict(best_state)
    net.eval()
    return FuelModel(list(features), mean, std, net), history, best


def regression_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    ss_res = float((err ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"MAE": float(np.abs(err).mean()),
            "RMSE": float(np.sqrt((err ** 2).mean())),
            "R2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")}
