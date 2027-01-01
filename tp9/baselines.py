"""TP9 : baselines naïves et intervalles tirés des résidus de validation.

Usage : python baselines.py --fold 1     (écrit work/preds/{naive,snaive24,snaive168}_fold1.pt)"""
import argparse
import time

import torch

from data import FOLDS, H, QUANTILES, load_windows
from metrics import save_preds


def naive(ctx: torch.Tensor) -> torch.Tensor:
    """Dernière valeur observée, répétée sur l'horizon. ctx (N, L) -> (N, H)."""
    return ctx[:, -1:].expand(-1, H)


def seasonal_naive(ctx: torch.Tensor, m: int) -> torch.Tensor:
    """ŷ_{T+h} = y_{T+h-m⌈h/m⌉} : on répète la dernière saison complète. ctx (N, L) -> (N, H)."""
    reps = -(-H // m)                                          # ⌈H/m⌉
    return ctx[:, -m:].repeat(1, reps)[:, :H]


def residual_quantiles(point_val, y_val, client_val, n_clients, alphas):
    """Quantiles empiriques des résidus de validation, par client (toutes heures de l'horizon
    confondues). Renvoie (C, K)."""
    r = y_val - point_val                                      # (N_val, H)
    out = torch.empty(n_clients, len(alphas))
    for c in range(n_clients):
        out[c] = torch.quantile(r[client_val == c].flatten(), alphas)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, choices=list(FOLDS), required=True)
    args = ap.parse_args()
    w = load_windows(args.fold)
    C = len(w["mu"])
    methods = {"naive": naive, "snaive24": lambda x: seasonal_naive(x, 24),
               "snaive168": lambda x: seasonal_naive(x, 168)}
    for name, f in methods.items():
        t0 = time.perf_counter()
        rq = residual_quantiles(f(w["ctx_val"]), w["y_val"], w["client_val"], C, QUANTILES)
        point = f(w["ctx_test"])                               # (N, H)
        q_hat = point.unsqueeze(-1) + rq[w["client_test"]].unsqueeze(1)    # (N, H, K)
        save_preds(name, w, q_hat, n_params=0, train_s=0.0,
                   infer_s=time.perf_counter() - t0, device="cpu", seed=0)