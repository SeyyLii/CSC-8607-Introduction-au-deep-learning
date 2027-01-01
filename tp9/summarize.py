"""TP9 : results.csv -> tableaux Markdown pour le rapport (moyenne sur les plis disponibles)."""
import csv
from collections import defaultdict
from statistics import mean, pstdev

rows = list(csv.DictReader(open("results.csv")))
by = defaultdict(dict)
for r in rows:
    by[r["model"]][int(r["fold"])] = r
ref = by.get("snaive24", {})


def agg(model, key):
    return [float(r[key]) for r in by[model].values()]


def gain(model):
    """Gain moyen de MASE par rapport à la naïve saisonnière (m = 24), pli par pli."""
    g = [1 - float(r["MASE"]) / float(ref[k]["MASE"]) for k, r in by[model].items() if k in ref]
    return f"{100 * mean(g):+.1f} %" if g else "n.d."


def is_leak_exp(m):
    return "leak" in m or m.endswith("-ref")


main = [m for m in by if not is_leak_exp(m)]
main.sort(key=lambda m: mean(agg(m, "CRPS")))
acc = [m for m in main if not m.endswith("-cpu")]   # mêmes prévisions que sur GPU : seul le coût change

print("### Précision (moyenne sur les plis, ± écart-type entre plis)\n")
print("| Modèle | Plis | MASE | Gain MASE / naïve saisonnière | CRPS (WQL) | Couverture 80 % | Largeur 80 % | Croisements |")
print("|---|---|---|---|---|---|---|---|")
for m in acc:
    mase, crps = agg(m, "MASE"), agg(m, "CRPS")
    print(f"| {m} | {len(mase)} | {mean(mase):.3f} ± {pstdev(mase):.3f} | {gain(m)} | "
          f"{mean(crps):.4f} ± {pstdev(crps):.4f} | {100 * mean(agg(m, 'cov80')):.1f} % | "
          f"{mean(agg(m, 'width80')):.3f} | {100 * mean(agg(m, 'crossing')):.2f} % |")

print("\n### Coût\n")
print("| Modèle | Paramètres | Entraînement (s, somme des plis) | Inférence (s / 1 000 fenêtres) | Matériel |")
print("|---|---|---|---|---|")
for m in main:
    r = next(iter(by[m].values()))
    print(f"| {m} | {int(r['n_params']):,} | {sum(agg(m, 'train_s')):.0f} | "
          f"{mean(agg(m, 'infer_s_per_1k')):.4f} | {r['device']} |".replace(",", " "))

leaks = sorted(m for m in by if is_leak_exp(m))
if leaks:
    print("\n### Expérience de fuite (exercice 4)\n")
    print("| Modèle | Pli | MASE | CRPS (WQL) |")
    print("|---|---|---|---|")
    for m in leaks:
        for k, r in sorted(by[m].items()):
            print(f"| {m} | {k} | {float(r['MASE']):.3f} | {float(r['CRPS']):.4f} |")