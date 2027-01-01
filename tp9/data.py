"""TP9 : données, plis du backtesting, normalisation par pli, fenêtres.

Conventions (identiques pour tous les modèles, baselines et Chronos-2 compris) :
  - série y : tableau (T, C) en kW, T = 26 304 heures (2012-2014), C = 321 clients ;
  - une fenêtre commence à l'origine t : contexte y[t-L:t], cible y[t:t+H] ;
  - L = 336 (deux semaines), H = 24 (le lendemain, heure par heure) ;
  - chaque pli k a trois blocs consécutifs : entraînement [0, train_end), validation
    [train_end, val_end) de 28 jours, test [val_end, test_end) de 28 jours ;
  - origines d'évaluation : une par jour à 00 h, sur la validation et sur le test.
"""
import hashlib
import os
import random

import numpy as np
import torch

DATA_DIR = os.environ.get("TP9_DATA", "./data")
WORK_DIR = os.environ.get("TP9_WORK", "./work")
L, H = 336, 24                    # contexte, horizon (en heures)
M = 24                            # saisonnalité utilisée par la MASE (convention GIFT-Eval)
VAL_DAYS = TEST_DAYS = 28
FOLDS = {1: "2014-04-07 00:00", 2: "2014-08-04 00:00", 3: "2014-12-01 00:00"}   # début du test
QUANTILES = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
MEDIAN = 4                        # indice de 0,5 dans QUANTILES


# ---------------------------------------------------------------- Reproductibilité
def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # fixe aussi la graine de tous les GPU


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------- Série
def load_series():
    """Renvoie y (T, C) float32 en kW, les horodatages (T,) et les noms des clients (C,)."""
    d = np.load(os.path.join(DATA_DIR, "electricity_hourly.npz"), allow_pickle=True)
    return d["y"], d["timestamps"], d["clients"]


def fold_bounds(timestamps, fold: int) -> dict:
    """Indices des trois blocs du pli : [0, train_end), [train_end, val_end), [val_end, test_end)."""
    test_start = int(np.flatnonzero(timestamps == FOLDS[fold])[0])
    val_end = test_start
    train_end = val_end - 24 * VAL_DAYS
    test_end = test_start + 24 * TEST_DAYS
    return {"train_end": train_end, "val_end": val_end, "test_end": test_end}


def fit_scaler(y: np.ndarray, train_end: int, eps: float = 1e-3):
    """Moyenne et écart-type de chaque client, calculés sur la partie entraînement du pli. (C,), (C,)"""
    past = y[:train_end]
    return past.mean(0), past.std(0) + eps


def mase_scale(y: np.ndarray, train_end: int, m: int = M, eps: float = 1e-3) -> np.ndarray:
    """Dénominateur de la MASE : erreur absolue moyenne de la naïve saisonnière (période m)
    sur la partie entraînement de chaque client. (C,)"""
    past = y[:train_end]
    return np.abs(past[m:] - past[:-m]).mean(0) + eps


def daily_origins(start: int, end: int) -> np.ndarray:
    """Origines à 00 h dont toute la cible [t, t+H) tient dans [start, end)."""
    return np.arange(start, end - H + 1, 24)


def windows_at(y: np.ndarray, origins: np.ndarray):
    """Toutes les fenêtres (client, origine) : contextes (N, L), cibles (N, H), clients (N,), origines (N,).

    Ordre : origine d'abord, puis client (les 321 séries d'une même origine sont contiguës)."""
    C = y.shape[1]
    t = np.repeat(origins, C)
    c = np.tile(np.arange(C), len(origins))
    ctx = y[t[:, None] + np.arange(-L, 0), c[:, None]]
    tgt = y[t[:, None] + np.arange(0, H), c[:, None]]
    return ctx, tgt, c, t


# ---------------------------------------------------------------- Entraînement
def sample_windows(yn: torch.Tensor, end: int, batch: int, gen: torch.Generator):
    """Tire `batch` fenêtres univariées au hasard (début s, client c) dont contexte ET cible
    tiennent dans [0, end). Équivalent vectorisé de SlidingWindowDataset (stride 1), mélangé
    sur les clients. Renvoie x (B, L) et y (B, H)."""
    T, C = yn.shape
    s = torch.randint(0, end - (L + H) + 1, (batch,), generator=gen).to(yn.device)
    c = torch.randint(0, C, (batch,), generator=gen).to(yn.device)
    idx = s[:, None] + torch.arange(L + H, device=yn.device)
    w = yn[idx, c[:, None]]
    return w[:, :L], w[:, L:]


# ---------------------------------------------------------------- Fenêtres d'évaluation figées
def windows_path(fold: int) -> str:
    return os.path.join(WORK_DIR, f"windows_fold{fold}.pt")


def load_windows(fold: int) -> dict:
    return torch.load(windows_path(fold), weights_only=True)


def windows_sha(w: dict) -> str:
    """Empreinte des fenêtres de test : chaque fichier de prédictions la recopie, evaluate.py la vérifie."""
    h = hashlib.sha256()
    for k in ("ctx_test", "y_test", "client_test", "origin_test"):
        h.update(w[k].numpy().tobytes())
    return h.hexdigest()[:16]