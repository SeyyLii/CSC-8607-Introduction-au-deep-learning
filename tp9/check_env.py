"""TP9 : versions, matériel, données partagées et un premier appel à Chronos-2 (hors ligne)."""
import os
import sys
import time

import numpy as np
import torch

print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "| CUDA", torch.version.cuda)
print("numpy       ", np.__version__)
for mod in ("pandas", "matplotlib", "tensorboard", "transformers", "chronos"):
    try:
        m = __import__(mod)
        print(f"{mod:12s}", getattr(m, "__version__", "?"))
    except ImportError:
        print(f"{mod:12s} ABSENT (voir l'exercice 0)")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU         ", p.name, f"| {p.total_memory / 1e9:.1f} Go")
print("CPU du job  ", len(os.sched_getaffinity(0)), "| OMP_NUM_THREADS =", os.environ.get("OMP_NUM_THREADS"))

path = os.path.join(os.environ.get("TP9_DATA", "./data"), "electricity_hourly.npz")
print(f"données      {'OK' if os.path.exists(path) else 'INTROUVABLES'} ({path})")
print("cache HF    ", os.environ.get("HF_HUB_CACHE"), "| hors ligne :", os.environ.get("HF_HUB_OFFLINE"))

# Chronos-2 (petit modèle, CPU) sur une sinusoïde de période 24 : la prévision doit la prolonger
from chronos import Chronos2Pipeline

pipe = Chronos2Pipeline.from_pretrained("autogluon/chronos-2-small", device_map="cpu")
t = torch.arange(336, dtype=torch.float32)
context = (10 + torch.sin(2 * torch.pi * t / 24)).view(1, 1, -1)    # (séries, variables, historique)
t0 = time.perf_counter()
quantiles, mean = pipe.predict_quantiles(context, prediction_length=24, quantile_levels=[0.1, 0.5, 0.9])
dt = time.perf_counter() - t0
truth = 10 + torch.sin(2 * torch.pi * torch.arange(336, 360) / 24)
print(f"Chronos-2-small : quantiles {tuple(quantiles[0].shape)}, MAE de la médiane "
      f"{(quantiles[0][0, :, 1] - truth).abs().mean():.3f} (amplitude 1), {1000 * dt:.0f} ms sur CPU")