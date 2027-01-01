"""TP9 : calcule les métriques de TOUTES les prédictions avec le même code (work/preds/ -> results.csv).

Refuse un fichier de prédictions fait sur d'autres fenêtres que celles du pli (empreinte différente)."""
import csv
import glob
import os

import torch

from data import FOLDS, MEDIAN, QUANTILES, WORK_DIR, load_windows, windows_path
from metrics import coverage, mase, wql

rows = []
for k in FOLDS:
    if not os.path.exists(windows_path(k)):
        continue
    w = load_windows(k)
    y, scale = w["y_test"], w["scale"][w["client_test"]]
    for path in sorted(glob.glob(os.path.join(WORK_DIR, "preds", f"*_fold{k}.pt"))):
        p = torch.load(path, weights_only=True)
        if p["windows_sha"] != w["sha"]:
            print(f"IGNORÉ {path} : fenêtres différentes ({p['windows_sha']} != {w['sha']})")
            continue
        q = p["q"]
        rows.append({
            "model": p["model"], "fold": k,
            "MASE": round(mase(y, q[..., MEDIAN], scale).mean().item(), 4),
            "CRPS": round(wql(y, q, QUANTILES), 4),
            "cov80": round(coverage(y, q[..., 0], q[..., -1]), 4),
            "width80": round(((q[..., -1] - q[..., 0]).mean() / y.abs().mean()).item(), 4),
            "crossing": round(p["crossing"], 4),
            "n_params": p["n_params"], "train_s": round(p["train_s"], 1),
            "infer_s_per_1k": round(1000 * p["infer_s"] / len(y), 4), "device": p["device"],
        })

with open("results.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
for r in rows:
    print(f"pli {r['fold']} {r['model']:28s} MASE {r['MASE']:.3f}  CRPS {r['CRPS']:.4f}  "
          f"couverture 80 % : {100 * r['cov80']:.1f} %  largeur {r['width80']:.3f}")
print(f"results.csv : {len(rows)} lignes")