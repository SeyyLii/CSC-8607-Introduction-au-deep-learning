"""TP8 : versions, matériel, données brutes, et test de FAISS dans le même processus que PyTorch."""
import os
import sys
import time

import numpy as np
import torch

print("python      ", sys.version.split()[0])
print("torch       ", torch.__version__, "| CUDA", torch.version.cuda)
print("numpy       ", np.__version__)
try:
    import faiss
except ImportError:
    sys.exit("faiss ABSENT : mamba install -c conda-forge faiss-cpu (voir l'exercice 0)")
print("faiss       ", faiss.__version__, "| GPU :", hasattr(faiss, "StandardGpuResources"))
try:
    import tensorboard
    print("tensorboard ", tensorboard.__version__)
except ImportError:
    print("tensorboard  ABSENT : mamba install tensorboard -c conda-forge")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU         ", p.name, f"| {p.total_memory / 1e9:.1f} Go")
print("CPU du job  ", len(os.sched_getaffinity(0)), "| OMP_NUM_THREADS =", os.environ.get("OMP_NUM_THREADS"))

raw = os.environ.get("TP8_RAW", "?")
for f in ("ratings.dat", "movies.dat", "users.dat"):
    path = os.path.join(raw, f)
    print(f"{f:12s} {'OK' if os.path.exists(path) else 'INTROUVABLE'} ({path})")

# Test : FAISS et PyTorch dans le même processus (conflits OpenMP possibles), résultats identiques
g = torch.Generator().manual_seed(0)
items = torch.nn.functional.normalize(torch.randn(5000, 64, generator=g), dim=1)
users = torch.nn.functional.normalize(torch.randn(1000, 64, generator=g), dim=1)
index = faiss.IndexFlatIP(64)
index.add(items.numpy())
t0 = time.perf_counter()
_, ids = index.search(users.numpy(), 10)
dt = time.perf_counter() - t0
ref = (users @ items.T).topk(10, dim=1).indices.numpy()
print(f"FAISS : top-10 identique à torch.topk pour {np.mean((ids == ref).all(axis=1)):.3f} des requêtes "
      f"({1000 * dt:.1f} ms pour 1 000 requêtes)")