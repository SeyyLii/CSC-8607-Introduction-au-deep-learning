"""TP8 : baselines sans réseau de neurones. Popularité et modèle constant (exercice 2), EASE (bonus).

Popularité : le même classement pour tout le monde, les films les plus vus à l'entraînement.
Constant : le même score pour tous les films (un modèle qui n'a rien appris).
EASE (Steck, 2019) : B = argmin ‖X − XB‖² + λ‖B‖², diag(B) = 0, solution exacte."""
import argparse
import time

import torch

from common import evaluate, full_report, get_device, item_counts, load_split, seen_mask

p = argparse.ArgumentParser()
p.add_argument("--model", choices=["pop", "const", "ease"], default="pop")
p.add_argument("--split", default="llo")
p.add_argument("--tag", default=None)
p.add_argument("--no-filter", action="store_true", help="question 2.3 : ne pas retirer les films déjà vus")
p.add_argument("--ties", choices=["pessimistic", "optimistic"], default="pessimistic")
p.add_argument("--lambdas", type=float, nargs="+", default=[100, 300, 1000, 3000], help="EASE : valeurs de λ")
args = p.parse_args()

device = get_device()
data = load_split(args.split, device)
U, I = data["n_users"], data["n_items"]
t0 = time.time()

if args.model == "pop":
    pop = item_counts(data).float()
    pop[0] = float("-inf")                                 # le remplissage n'est jamais recommandé

    def score_fn(u):
        return pop.expand(len(u), -1)                      # même score pour tous
    extra = {"lambda": ""}                                 # même nombre de colonnes que EASE dans le CSV
elif args.model == "const":
    def score_fn(u):
        return torch.zeros(len(u), I + 1, device=device)   # tous les films ex aequo
    extra = {}
else:
    X = torch.zeros(U, I + 1, device=device)
    X[data["train_u"], data["train_i"]] = 1.0
    G = X.T @ X                                            # (I+1, I+1) : co-occurrences
    seen_val = seen_mask(data, "val")
    best = None
    for lam in args.lambdas:                               # λ choisi sur la validation
        P = torch.linalg.inv(G + lam * torch.eye(I + 1, device=device))
        B = -P / torch.diag(P)[None, :]                    # B_ij = −P_ij / P_jj
        B.fill_diagonal_(0.0)
        ev = evaluate(lambda u: X[u] @ B, seen_val, data["val_u"], data["val_i"], topk_lists=0)
        print(f"EASE λ = {lam:g} : NDCG@10 val {ev['NDCG@10']:.4f}")
        if best is None or ev["NDCG@10"] > best[0]:
            best = (ev["NDCG@10"], lam, B)
    _, lam, B = best
    X_test = X.clone()                                     # au test, la cible de validation est connue
    X_test[data["val_u"], data["val_i"]] = 1.0
    X_test[data["gap_u"], data["gap_i"]] = 1.0

    def score_fn(u):
        return X_test[u] @ B
    extra = {"lambda": lam}

tag = args.tag or args.model + ("-nofilter" if args.no_filter else "") + ("-optimistic" if args.ties == "optimistic" else "")
if args.no_filter or args.ties != "pessimistic" or args.model == "const":
    # Variantes des questions 2.3 et 2.4 : seulement les métriques de précision
    ev = evaluate(score_fn, seen_mask(data, "test"), data["test_u"], data["test_i"],
                  ties=args.ties, filter_seen=not args.no_filter, topk_lists=0)
    print(tag, {k: round(v, 4) for k, v in ev.items() if k.startswith(("R@", "NDCG"))})
else:
    row, _ = full_report(tag, args.model, data, score_fn, extra=extra, csv_path="results_baselines.csv")
    print(row)
print(f"{time.time() - t0:.1f} s")