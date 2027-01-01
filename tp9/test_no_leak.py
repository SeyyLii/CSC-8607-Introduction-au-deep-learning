"""TP9 : tests anti-fuite. Lancer après make_eval_windows.py ; tout doit afficher OK."""
import numpy as np
import torch

from data import (FOLDS, H, L, VAL_DAYS, fit_scaler, fold_bounds, load_series, load_windows,
                  sample_windows, windows_sha)

y, ts, _ = load_series()
fails = 0


def check(name, ok):
    global fails
    fails += not ok
    print(f"{'OK   ' if ok else 'ÉCHEC'} {name}")


for k in FOLDS:
    b = fold_bounds(ts, k)
    w = load_windows(k)
    print(f"--- pli {k}")
    check("blocs dans l'ordre, validation de 28 jours",
          0 < b["train_end"] < b["val_end"] < b["test_end"] <= len(y)
          and b["val_end"] - b["train_end"] == 24 * VAL_DAYS)
    # 1. La normalisation ne dépend pas de ce qui suit l'entraînement
    y2 = y.copy()
    y2[b["train_end"]:] *= 10
    mu, sd = fit_scaler(y, b["train_end"])
    mu2, sd2 = fit_scaler(y2, b["train_end"])
    check("scaler insensible à la validation et au test", np.allclose(mu, mu2) and np.allclose(sd, sd2))
    check("scaler du fichier = scaler recalculé", np.allclose(w["mu"].numpy(), mu))
    # 2. Fenêtres de test : contexte juste avant l'origine, cible à partir de l'origine
    t, c = w["origin_test"].numpy(), w["client_test"].numpy()
    i = np.random.default_rng(0).integers(0, len(t), 200)
    check("contexte = y[t-L:t] et cible = y[t:t+H]",
          all(np.array_equal(w["ctx_test"][j].numpy(), y[t[j] - L:t[j], c[j]]) and
              np.array_equal(w["y_test"][j].numpy(), y[t[j]:t[j] + H, c[j]]) for j in i))
    check("cibles de test dans le bloc de test", t.min() >= b["val_end"] and t.max() + H <= b["test_end"])
    check("origines à 00 h", all(str(ts[o]).endswith("00:00") for o in np.unique(t)))
    tv = w["origin_val"].numpy()
    check("cibles de validation dans le bloc de validation",
          tv.min() >= b["train_end"] and tv.max() + H <= b["val_end"])
    # 3. Les fenêtres d'entraînement ne voient jamais la validation ni le test
    yn = torch.arange(len(y), dtype=torch.float32)[:, None].expand(-1, y.shape[1])
    x, tgt = sample_windows(yn, b["train_end"], 100_000, torch.Generator().manual_seed(0))
    check("fenêtres d'entraînement dans [0, train_end)", int(tgt.max()) < b["train_end"])
    check("empreinte des fenêtres inchangée", windows_sha(w) == w["sha"])
print("TOUS LES TESTS PASSENT" if fails == 0 else f"{fails} TEST(S) EN ÉCHEC")