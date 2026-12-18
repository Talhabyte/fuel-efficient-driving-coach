"""ANFIS (Jang, 1993) - first-order Sugeno, written in PyTorch.

Layer 1  Gaussian membership functions, 3 per input (learned centres/widths)
Layer 2  rule firing strength = product of memberships (grid: 3^4 = 81 rules)
Layer 3  normalisation  w_i / sum(w)
Layer 4  rule output   f_i = p_i . x + r_i   (linear consequent)
Layer 5  sum           y = sum(wn_i * f_i)

Hybrid learning, as in the original paper:
  forward pass : premise fixed  -> consequents by (ridge) least squares
  backward pass: consequents fixed -> premise parameters by gradient descent
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

LEVELS = ["Low", "Medium", "High"]


class ANFIS(nn.Module):
    def __init__(self, input_names, lo, hi, n_mfs: int = 3):
        super().__init__()
        self.input_names = list(input_names)
        n = len(self.input_names)
        self.n_in, self.n_mfs = n, n_mfs
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float32))
        # evenly spaced Gaussians on the normalised [0, 1] range
        self.centers = nn.Parameter(torch.linspace(0, 1, n_mfs).repeat(n, 1))
        self.log_sigma = nn.Parameter(torch.full((n, n_mfs), float(np.log(0.5 / (n_mfs - 1)))))
        rules = torch.tensor(list(itertools.product(range(n_mfs), repeat=n)), dtype=torch.long)
        self.register_buffer("rule_idx", rules)                       # (R, n)
        self.register_buffer("theta", torch.zeros(len(rules), n + 1))  # (R, n+1)

    @property
    def n_rules(self):
        return self.rule_idx.shape[0]

    def normalise(self, x):
        return ((x - self.lo) / (self.hi - self.lo)).clamp(-0.25, 1.25)

    def memberships(self, xn):
        s = self.log_sigma.exp()
        return torch.exp(-0.5 * ((xn[:, :, None] - self.centers[None]) / s[None]) ** 2)  # (N, n, M)

    def firing(self, xn):
        mu = self.memberships(xn)
        w = torch.ones(xn.shape[0], self.n_rules, device=xn.device)
        for i in range(self.n_in):
            w = w * mu[:, i, self.rule_idx[:, i]]
        return w / (w.sum(1, keepdim=True) + 1e-12), w

    def forward(self, x):
        xn = self.normalise(x)
        wn, _ = self.firing(xn)
        xa = torch.cat([xn, torch.ones(len(xn), 1)], 1)
        f = xa @ self.theta.T                       # (N, R)
        return (wn * f).sum(1)

    @torch.no_grad()
    def lse_step(self, x, y, ridge: float = 1e-3):
        xn = self.normalise(x)
        wn, _ = self.firing(xn)
        xa = torch.cat([xn, torch.ones(len(xn), 1)], 1)
        phi = (wn[:, :, None] * xa[:, None, :]).reshape(len(xn), -1).double()
        A = phi.T @ phi + ridge * torch.eye(phi.shape[1], dtype=torch.float64)
        b = phi.T @ y.double()
        self.theta.copy_(torch.linalg.solve(A, b).reshape(self.n_rules, -1).float())

    # ---- interpretation ------------------------------------------------------
    @torch.no_grad()
    def mf_params(self):
        """Learned Gaussians in ORIGINAL units, sorted low -> high."""
        out = {}
        scale = (self.hi - self.lo)
        for i, name in enumerate(self.input_names):
            c = (self.centers[i] * scale[i] + self.lo[i]).numpy()
            s = (self.log_sigma[i].exp() * scale[i]).numpy()
            order = np.argsort(c)
            out[name] = [{"label": LEVELS[k], "center": float(c[j]), "sigma": float(s[j])}
                         for k, j in enumerate(order)]
        return out

    @torch.no_grad()
    def rule_usage(self, x):
        """Mean normalised firing strength of every rule over a data set."""
        wn, _ = self.firing(self.normalise(torch.as_tensor(np.asarray(x, np.float32))))
        return wn.mean(0).numpy()

    def rule_text(self, r: int) -> str:
        order = {}
        with torch.no_grad():
            for i in range(self.n_in):
                order[i] = np.argsort(np.argsort(self.centers[i].numpy()))
        parts = [f"{self.input_names[i]} is {LEVELS[order[i][int(self.rule_idx[r, i])]]}"
                 for i in range(self.n_in)]
        th = self.theta[r].numpy()
        rhs = " + ".join(f"{th[i]:+.2f}*{self.input_names[i]}'" for i in range(self.n_in))
        return "IF " + " AND ".join(parts) + f" THEN ratio = {rhs} {th[-1]:+.2f}"

    # ---- persistence ---------------------------------------------------------
    def save(self, path: Path):
        torch.save(self.state_dict(), path.with_suffix(".pt"))
        path.with_suffix(".json").write_text(json.dumps({
            "inputs": self.input_names, "lo": self.lo.tolist(), "hi": self.hi.tolist(),
            "n_mfs": self.n_mfs}, indent=2))

    @classmethod
    def load(cls, path: Path) -> "ANFIS":
        meta = json.loads(path.with_suffix(".json").read_text())
        m = cls(meta["inputs"], meta["lo"], meta["hi"], meta["n_mfs"])
        m.load_state_dict(torch.load(path.with_suffix(".pt"), map_location="cpu"))
        m.eval()
        return m

    def predict(self, X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self(torch.as_tensor(np.asarray(X, np.float32))).numpy()


def train_anfis(Xtr, ytr, Xva, yva, names, epochs=150, gd_steps=5, lr=0.02,
                patience=20, log=print, seed=42):
    torch.manual_seed(seed)
    lo = np.percentile(Xtr, 1, axis=0)
    hi = np.percentile(Xtr, 99, axis=0)
    hi = np.where(hi - lo < 1e-6, lo + 1.0, hi)
    m = ANFIS(names, lo, hi)
    xt, yt = (torch.as_tensor(np.asarray(Xtr, np.float32)), torch.as_tensor(np.asarray(ytr, np.float32)))
    xv, yv = (torch.as_tensor(np.asarray(Xva, np.float32)), torch.as_tensor(np.asarray(yva, np.float32)))
    opt = torch.optim.Adam([m.centers, m.log_sigma], lr=lr)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(1, epochs + 1):
        m.lse_step(xt, yt)                       # forward pass: consequents
        for _ in range(gd_steps):                # backward pass: premises
            opt.zero_grad()
            loss = ((m(xt) - yt) ** 2).mean()
            loss.backward()
            opt.step()
            with torch.no_grad():                # keep MFs sensible
                m.log_sigma.clamp_(np.log(0.05), np.log(1.0))
        with torch.no_grad():
            m.lse_step(xt, yt)
            tr_rmse = float(((m(xt) - yt) ** 2).mean().sqrt())
            va_rmse = float(((m(xv) - yv) ** 2).mean().sqrt())
        hist.append({"epoch": ep, "train_rmse": tr_rmse, "val_rmse": va_rmse})
        if ep % 10 == 0 or ep == 1:
            log(f"    epoch {ep:3d}  train RMSE {tr_rmse:.4f}  val RMSE {va_rmse:.4f}")
        if va_rmse < best - 1e-5:
            best, bad = va_rmse, 0
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"    early stop at epoch {ep} (best val RMSE {best:.4f})")
                break
    m.load_state_dict(best_state)
    m.eval()
    return m, hist
