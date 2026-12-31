"""TP8 : test de softmax_in_batch sur CPU (question 3.1)."""
import math

import torch
import torch.nn.functional as F

from losses import softmax_in_batch

torch.manual_seed(0)
B, I = 512, 3706
u = F.normalize(torch.randn(B, 64), dim=1)
ids = torch.randperm(I)[:B] + 1                              # B films distincts
print("utilisateur = film    :", softmax_in_batch(u, u, ids).item())
print("vecteurs indépendants :", softmax_in_batch(u, F.normalize(torch.randn(B, 64), dim=1), ids).item())
e = u[:1].expand(B, -1)
print("tous égaux            :", softmax_in_batch(e, e, ids).item(), "| log(B) =", math.log(B))
x = u[:1].expand(2, -1)
print("un film deux fois     :", softmax_in_batch(x, x, torch.tensor([7, 7])).item())
lq = torch.full((I + 1,), math.log(1 / I))
print("logQ uniforme         :", softmax_in_batch(u, u, ids, log_q=lq).item())