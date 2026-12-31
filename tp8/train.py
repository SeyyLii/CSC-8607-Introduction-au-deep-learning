"""TP8 : Two-Tower / factorisation matricielle, entraîné avec une perte pointwise, pairwise ou listwise.

Toutes les paires (u, i) d'entraînement restent sur le GPU : un batch est une tranche d'une permutation.
L'époque retenue est celle du meilleur NDCG@10 de validation ; le test n'est mesuré qu'une fois."""
import argparse
import copy
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from common import (TwoTower, evaluate, full_report, get_device, item_counts, load_split,
                    seed_everything, seen_mask)
from losses import bce, bpr, softmax_in_batch

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--split", default="llo")
p.add_argument("--loss", required=True, choices=["softmax", "bce", "bpr"])
p.add_argument("--logq", action="store_true", help="correction logQ (softmax in-batch seulement)")
p.add_argument("--features", action="store_true", help="genres, année ; sexe, âge, profession")
p.add_argument("--tau", type=float, default=0.1)
p.add_argument("--dim", type=int, default=64)
p.add_argument("--batch-size", type=int, default=1024)
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-minutes", type=float, default=1e9)
p.add_argument("--out", default="checkpoints")
args = p.parse_args()

seed_everything(args.seed)
device = get_device()
data = load_split(args.split, device)
U, I = data["n_users"], data["n_items"]
os.makedirs(args.out, exist_ok=True)
writer = SummaryWriter(f"runs/tt_{args.tag}")

feats = dict(user_feats=data["user_feats"], item_feats=data["item_feats"]) if args.features else {}
model = TwoTower(U, I, args.dim, tau=args.tau, **feats).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)

cnt = item_counts(data).float()
log_q = torch.log((cnt / cnt.sum()).clamp(min=1e-12))         # log Q(j) : fréquence d'entraînement
seen_val = seen_mask(data, "val")
train_u, train_i = data["train_u"], data["train_i"]
n = len(train_u)
g = torch.Generator(device=device).manual_seed(args.seed)


def score_fn(u):
    phi, psi = model.user(u), model.item(torch.arange(I + 1, device=device))
    return phi @ psi.T / args.tau


t_start, best = time.time(), (-1.0, 0, None)
for epoch in range(1, args.epochs + 1):
    model.train()
    t0, run, easy = time.time(), 0.0, 0.0
    perm = torch.randperm(n, device=device, generator=g)
    n_batches = n // args.batch_size                          # dernier batch incomplet ignoré
    for b in range(n_batches):
        idx = perm[b * args.batch_size:(b + 1) * args.batch_size]
        u, i = train_u[idx], train_i[idx]
        if args.loss == "softmax":
            loss = softmax_in_batch(model.user(u), model.item(i), i, args.tau, log_q if args.logq else None)
        else:
            j = torch.randint(1, I + 1, (len(u),), device=device, generator=g)
            phi = model.user(u)
            s_pos = (phi * model.item(i)).sum(-1) / args.tau
            s_neg = (phi * model.item(j)).sum(-1) / args.tau
            loss = bce(s_pos, s_neg) if args.loss == "bce" else bpr(s_pos, s_neg)
            easy += (torch.sigmoid(s_pos - s_neg) > 0.99).float().mean().item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += loss.item()
    model.eval()
    ev = evaluate(score_fn, seen_val, data["val_u"], data["val_i"], topk_lists=0)
    writer.add_scalar("train/loss", run / n_batches, epoch)
    writer.add_scalar("val/NDCG@10", ev["NDCG@10"], epoch)
    writer.add_scalar("val/R@10", ev["R@10"], epoch)
    if args.loss != "softmax":
        writer.add_scalar("train/easy_frac", easy / n_batches, epoch)
    if ev["NDCG@10"] > best[0]:
        best = (ev["NDCG@10"], epoch, copy.deepcopy(model.state_dict()))
    print(f"époque {epoch:2d} perte {run / n_batches:.4f} NDCG@10 val {ev['NDCG@10']:.4f}"
          + (f" paires faciles {easy / n_batches:.3f}" if args.loss != "softmax" else "")
          + f" {time.time() - t0:.1f} s", flush=True)
    if (time.time() - t_start) / 60 > args.max_minutes:
        print("arrêt : budget de temps atteint")
        break

model.load_state_dict(best[2])                                # meilleure époque
model.eval()
train_min = (time.time() - t_start) / 60
extra = dict(loss=args.loss, logq=int(args.logq), features=int(args.features), tau=args.tau,
             dim=args.dim, seed=args.seed, best_epoch=best[1], NDCG10_val=round(best[0], 4),
             train_min=round(train_min, 2))
row, _ = full_report(args.tag, "two-tower", data, score_fn, extra=extra, csv_path="results_tt.csv")
print(row)
phi, psi = model.all_embeddings(U, I)
if args.split == "llo":                                       # embeddings pour FAISS
    torch.save({"user_emb": phi.cpu(), "item_emb": psi.cpu(), "args": vars(args)},
               f"{args.out}/tt_{args.tag}.pt")
writer.close()