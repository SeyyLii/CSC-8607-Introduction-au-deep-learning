"""TP9 : perte pinball, métriques (MASE, CRPS, couverture) et format commun des prédictions."""
import os

import torch

from data import WORK_DIR


# ---------------------------------------------------------------- Perte
def pinball_loss(q_hat: torch.Tensor, y: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """q_hat (B, H, K) quantiles prédits, y (B, H) observé, alphas (K,) niveaux. Renvoie (B, H, K)."""
    u = y.unsqueeze(-1) - q_hat
    return torch.maximum(alphas * u, (alphas - 1) * u)


# ---------------------------------------------------------------- Métriques
def mase(y: torch.Tensor, y_hat: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """MASE de chaque fenêtre : MAE sur l'horizon / MAE de la naïve saisonnière sur l'entraînement.
    y, y_hat (N, H) ; scale (N,) : échelle du client de chaque fenêtre."""
    return (y - y_hat).abs().mean(1) / scale


def crps_from_quantiles(y: torch.Tensor, q_hat: torch.Tensor, alphas: torch.Tensor) -> torch.Tensor:
    """CRPS approché de chaque point : (2/K) Σ_k ρ_αk(y - q_k). y (N, H), q_hat (N, H, K) -> (N, H)."""
    return 2 * pinball_loss(q_hat, y, alphas).mean(-1)


def wql(y: torch.Tensor, q_hat: torch.Tensor, alphas: torch.Tensor) -> float:
    """CRPS normalisé (weighted quantile loss) : Σ CRPS / Σ |y|, sans unité, comparable entre plis."""
    return (crps_from_quantiles(y, q_hat, alphas).sum() / y.abs().sum()).item()


def coverage(y: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> float:
    """Part des valeurs observées dans [lo, hi]."""
    return ((y >= lo) & (y <= hi)).float().mean().item()


def crossing_rate(q_hat: torch.Tensor) -> float:
    """Part des couples de quantiles voisins dans le mauvais ordre (q_k > q_{k+1})."""
    return (q_hat[..., 1:] < q_hat[..., :-1]).float().mean().item()


# ---------------------------------------------------------------- Prédictions
def save_preds(name: str, w: dict, q_hat: torch.Tensor, **meta) -> str:
    """Enregistre les quantiles prédits (N, H, K), en kW, sur les fenêtres de test du pli.

    meta : n_params, train_s, infer_s (secondes pour toutes les fenêtres), device, seed..."""
    assert q_hat.shape[:2] == w["y_test"].shape, (q_hat.shape, w["y_test"].shape)
    os.makedirs(os.path.join(WORK_DIR, "preds"), exist_ok=True)
    crossing = crossing_rate(q_hat)
    q_hat = q_hat.float().cpu().sort(dim=-1).values          # réordonne les quantiles
    path = os.path.join(WORK_DIR, "preds", f"{name}_fold{w['fold']}.pt")
    torch.save({"q": q_hat, "model": name, "fold": w["fold"], "windows_sha": w["sha"],
                "crossing": crossing, **meta}, path)
    print(f"{path} : {tuple(q_hat.shape)}, croisements {100 * crossing:.2f} %")
    return path