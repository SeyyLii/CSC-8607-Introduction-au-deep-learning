"""TP9 : coût total (entraînement + inférence des trois plis) contre CRPS, un point par modèle.

La naïve (dernière valeur) est affichée à l'écran mais pas tracée : son CRPS écraserait l'échelle."""
import csv
from collections import defaultdict
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_TEST = 8988                     # fenêtres de test par pli
FAMILIES = {
    "baselines (CPU)": ("#257de0", "o", ["naive", "snaive24", "snaive168"]),
    "entraînés (H100)": ("#f47230", "s", ["dlinear", "lstm", "tcn", "patchtst"]),
    "zéro-shot (L4)": ("#00b894", "^", ["chronos-2-small", "chronos-2", "chronos-2-synth"]),
}
by = defaultdict(list)
for r in csv.DictReader(open("results.csv")):
    by[r["model"]].append(r)

fig, ax = plt.subplots(figsize=(9, 5))
for label, (color, marker, models) in FAMILIES.items():
    pts = []
    for m in models:
        if m not in by:
            continue
        cost = sum(float(r["train_s"]) + float(r["infer_s_per_1k"]) * N_TEST / 1000 for r in by[m])
        crps = mean(float(r["CRPS"]) for r in by[m])
        print(f"{m:16s} coût total {cost:8.2f} s  CRPS {crps:.4f}")
        if m == "naive":
            continue
        pts.append((cost, crps))
        left = marker == "s"                              # modèles entraînés : nom à gauche du point
        ax.annotate(m, (cost, crps), xytext=(-8 if left else 8, 0), textcoords="offset points",
                    ha="right" if left else "left", va="center", fontsize=9, color="#191919")
    if pts:
        ax.scatter(*zip(*pts), s=70, color=color, marker=marker, edgecolor="white", linewidth=1.5, label=label, zorder=3)
ax.set_xscale("log")
ax.margins(0.18, 0.12)
ax.set_xlabel("coût total sur les trois plis (s, échelle log)")
ax.set_ylabel("CRPS (WQL), moyenne des plis")
ax.grid(color="#e6e6e6", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig("figs/cout_crps.png", dpi=120)
print("figs/cout_crps.png")