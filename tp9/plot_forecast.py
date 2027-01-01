"""TP9 : trace la médiane et l'intervalle 80 % de plusieurs modèles pour une fenêtre de test.

Usage : python plot_forecast.py --fold 3 --client MT_297 --day 2014-12-15 [--models snaive24 dlinear]"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data import MEDIAN, QUANTILES, WORK_DIR, load_series, load_windows
from metrics import crps_from_quantiles

ap = argparse.ArgumentParser()
ap.add_argument("--fold", type=int, default=3)
ap.add_argument("--client", default="MT_297", help="nom (MT_297) ou indice du client")
ap.add_argument("--day", default="2014-12-15")
ap.add_argument("--models", nargs="+", default=["snaive24", "dlinear", "patchtst", "chronos-2"])
args = ap.parse_args()

_, ts, clients = load_series()
w = load_windows(args.fold)
c = int(args.client) if args.client.isdigit() else int(np.flatnonzero(clients == args.client)[0])
origin = int(np.flatnonzero(ts == f"{args.day} 00:00")[0])
i = int(((w["origin_test"] == origin) & (w["client_test"] == c)).nonzero()[0])
ctx, y = w["ctx_test"][i], w["y_test"][i]

models = [m for m in args.models if os.path.exists(os.path.join(WORK_DIR, "preds", f"{m}_fold{args.fold}.pt"))]
fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.2), sharey=True, squeeze=False)
for ax, m in zip(axes[0], models):
    q = torch.load(os.path.join(WORK_DIR, "preds", f"{m}_fold{args.fold}.pt"), weights_only=True)["q"][i]
    crps = crps_from_quantiles(y[None], q[None], QUANTILES).mean().item()
    ax.plot(range(-72, 0), ctx[-72:], color="grey", lw=1)
    ax.plot(range(24), y, color="black", lw=1.5, label="observé")
    ax.fill_between(range(24), q[:, 0], q[:, -1], alpha=0.3, label="80 %")
    ax.plot(range(24), q[:, MEDIAN], lw=1.5, label="médiane")
    ax.set_title(f"{m}\nCRPS {crps:.1f} kWh")
    ax.set_xlabel("heures depuis l'origine")
    width = q[:, -1] - q[:, 0]
    print(f"{m:12s} largeur de l'intervalle à 80 % : min {width.min():.1f} à {int(width.argmin())} h, "
          f"max {width.max():.1f} à {int(width.argmax())} h, CRPS {crps:.1f} kWh")
axes[0, 0].set_ylabel(f"{clients[c]} (kWh)")
axes[0, 0].legend(fontsize=8)
fig.suptitle(f"Pli {args.fold}, prévision du {args.day}")
fig.tight_layout()
path = f"figs/prevision_{args.day}_{clients[c]}.png"
fig.savefig(path, dpi=120)
print(path)