"""TP9 : regarder la série avant de modéliser (figures dans figs/, statistiques à l'écran)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_series

y, ts, clients = load_series()
idx = pd.DatetimeIndex(pd.to_datetime(ts))
T, C = y.shape
scale = y.mean(0)
print(f"{T} heures ({ts[0]} -> {ts[-1]}), {C} clients")
print(f"consommation moyenne par client (kW) : min {scale.min():.2f}, médiane {np.median(scale):.0f}, "
      f"max {scale.max():.0f}, rapport max/min {scale.max() / scale.min():.0f}")
print(f"plus petit client : {clients[scale.argmin()]}, plus gros : {clients[scale.argmax()]} "
      f"({100 * scale.max() / scale.sum():.1f} % de la consommation totale)")

# 1. Trois clients (petit, médian, grand) sur quatre semaines
order = np.argsort(scale)
pick = [order[C // 20], order[C // 2], order[-1]]
fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
sl = slice(int(np.flatnonzero(ts == "2013-06-03 00:00")[0]), None)
for ax, c in zip(axes, pick):
    ax.plot(idx[sl][: 24 * 28], y[sl, c][: 24 * 28], lw=0.8)
    ax.set_ylabel(f"{clients[c]}\n(kW)")
fig.suptitle("Trois clients, quatre semaines de juin 2013")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig("figs/clients.png", dpi=120)

# 2. Profils moyens : heure de la journée x jour de la semaine (chaque client ramené à sa moyenne)
z = pd.DataFrame(y / scale, index=idx).mean(axis=1)            # profil agrégé, sans unité
prof = z.groupby([idx.dayofweek, idx.hour]).mean().unstack()   # (7 jours, 24 heures)
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(prof.to_numpy().ravel())
ax.set_xticks(np.arange(0, 168, 24), ["lun", "mar", "mer", "jeu", "ven", "sam", "dim"])
ax.set_ylabel("conso / moyenne du client")
ax.set_title("Semaine type (moyenne 2012-2014)")
fig.tight_layout()
fig.savefig("figs/semaine_type.png", dpi=120)
print("moyenne par jour (lun -> dim) :", " ".join(f"{v:.3f}" for v in prof.mean(axis=1)))
h_mean = prof.mean(axis=0)
print(f"profil horaire moyen : min {h_mean.min():.2f} à {h_mean.idxmin()} h, max {h_mean.max():.2f} à {h_mean.idxmax()} h")

# 3. Changements d'heure : la nuit du dernier dimanche de mars et d'octobre
fig, ax = plt.subplots(figsize=(11, 3.5))
for d in ["2013-03-31", "2013-10-27", "2013-04-07"]:
    i = int(np.flatnonzero(ts == f"{d} 00:00")[0])
    ax.plot(range(-24, 24), z.iloc[i - 24:i + 24].to_numpy(), label=d, marker=".")
ax.axvline(1, color="grey", ls=":")
ax.legend()
ax.set_xlabel("heures depuis minuit")
ax.set_title("Nuits de changement d'heure (et un dimanche ordinaire)")
fig.tight_layout()
fig.savefig("figs/changement_heure.png", dpi=120)
for d in ["2012-03-25", "2013-03-31", "2014-03-30", "2012-10-28", "2013-10-27", "2014-10-26"]:
    i = int(np.flatnonzero(ts == f"{d} 01:00")[0])
    print(f"{d} 01 h : {z.iloc[i]:.2f} x la moyenne (00 h : {z.iloc[i - 1]:.2f}, 02 h : {z.iloc[i + 1]:.2f})")

# 4. Zéros : clients qui s'arrêtent, compteurs muets
zero = (y == 0).mean(0)
print(f"clients avec plus de 1 % d'heures à zéro : {(zero > 0.01).sum()} ; plus de 10 % : {(zero > 0.1).sum()}")
last = [ts[np.flatnonzero(y[:, c] > 0)[-1]] for c in np.flatnonzero(zero > 0.1)]
print("dernière heure non nulle de ces clients :", sorted(last)[:5], "...")
print("figures : figs/clients.png, figs/semaine_type.png, figs/changement_heure.png")