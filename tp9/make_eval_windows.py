"""TP9 : fige les fenêtres de validation et de test de chaque pli (work/windows_fold{1,2,3}.pt).

Tous les modèles lisent ces fichiers : mêmes contextes, mêmes cibles, même ordre. Les valeurs
restent en kW ; chaque modèle normalise lui-même avec mu et sd (calculés sur l'entraînement du pli)."""
import os

import numpy as np
import torch

from data import (FOLDS, H, L, WORK_DIR, daily_origins, fit_scaler, fold_bounds, load_series,
                  mase_scale, windows_at, windows_path, windows_sha)

y, ts, clients = load_series()
os.makedirs(WORK_DIR, exist_ok=True)
print(f"série : {y.shape[0]} h x {y.shape[1]} clients ({ts[0]} -> {ts[-1]}), L = {L}, H = {H}")
for k in FOLDS:
    b = fold_bounds(ts, k)
    mu, sd = fit_scaler(y, b["train_end"])
    w = {"fold": k, **b, "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd),
         "scale": torch.from_numpy(mase_scale(y, b["train_end"]))}
    for split, (lo, hi) in {"val": (b["train_end"], b["val_end"]),
                            "test": (b["val_end"], b["test_end"])}.items():
        ctx, tgt, c, t = windows_at(y, daily_origins(lo, hi))
        w[f"ctx_{split}"], w[f"y_{split}"] = torch.from_numpy(ctx), torch.from_numpy(tgt)
        w[f"client_{split}"], w[f"origin_{split}"] = torch.from_numpy(c), torch.from_numpy(t)
    w["sha"] = windows_sha(w)
    torch.save(w, windows_path(k))
    print(f"pli {k} : entraînement {ts[0]} -> {ts[b['train_end'] - 1]} ({b['train_end']} h), "
          f"validation -> {ts[b['val_end'] - 1]}, test -> {ts[b['test_end'] - 1]} | "
          f"{len(w['y_val'])} fenêtres de validation, {len(w['y_test'])} de test | sha {w['sha']}")