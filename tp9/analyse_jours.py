"""TP9 : MASE par jour de test (question 3.1) : quels jours chaque naïve se trompe-t-elle ?"""
import os

import numpy as np
import pandas as pd
import torch

from data import FOLDS, MEDIAN, WORK_DIR, load_series, load_windows
from metrics import mase

MODELS = ["snaive24", "snaive168", "patchtst", "chronos-2"]
JOURS = ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"]
_, ts, _ = load_series()
out = []
for k in FOLDS:
    w = load_windows(k)
    for m in MODELS:
        path = os.path.join(WORK_DIR, "preds", f"{m}_fold{k}.pt")
        if os.path.exists(path):
            e = mase(w["y_test"], torch.load(path, weights_only=True)["q"][..., MEDIAN],
                     w["scale"][w["client_test"]]).numpy()
            out.append(pd.DataFrame({"pli": k, "modele": m, "jour": pd.to_datetime(ts[w["origin_test"].numpy()]), "mase": e}))
d = pd.concat(out).groupby(["pli", "modele", "jour"])["mase"].mean().reset_index()
d["sem"] = d["jour"].dt.dayofweek
print("MASE moyenne par jour de la semaine (trois plis)")
t = d.pivot_table(index="modele", columns="sem", values="mase").reindex([m for m in MODELS if m in set(d["modele"])])
print(t.set_axis(JOURS, axis=1).round(2).to_string())
for k in FOLDS:
    p = d[d["pli"] == k].pivot(index="jour", columns="modele", values="mase")
    print(f"\npli {k} : les 6 jours les plus difficiles pour snaive24")
    print(p.sort_values("snaive24", ascending=False).head(6).round(2).to_string())
p = d[d["pli"] == 3].pivot(index="jour", columns="modele", values="mase")
print("\npli 3 : autour de Noël")
print(p.loc["2014-12-22":].round(2).to_string())