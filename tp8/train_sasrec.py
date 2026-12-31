"""TP8 : SASRec (Kang et McAuley, 2018), entraîné avec une entropie croisée sur tout le catalogue.

Chaque utilisateur est la séquence chronologique de ses films ; à chaque position, le modèle prédit le
film suivant. Remplissage à gauche (identifiant 0). L'état du dernier pas sert de φ(u)."""
import argparse
import copy
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from common import evaluate, full_report, get_device, load_split, seed_everything, seen_mask

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True)
p.add_argument("--split", default="llo")
p.add_argument("--max-len", type=int, default=200)
p.add_argument("--dim", type=int, default=64)
p.add_argument("--layers", type=int, default=2)
p.add_argument("--heads", type=int, default=2)
p.add_argument("--dropout", type=float, default=0.2)
p.add_argument("--batch-size", type=int, default=128)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--eval-every", type=int, default=5)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--shuffle-train", action="store_true", help="ablation : ordre des séquences mélangé")
p.add_argument("--padding-mask", action="store_true", help="question 5.3 : ajoute src_key_padding_mask")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--max-minutes", type=float, default=1e9)
p.add_argument("--out", default="checkpoints")
args = p.parse_args()

seed_everything(args.seed)
device = get_device()
data = load_split(args.split, device)
U, I, L = data["n_users"], data["n_items"], args.max_len
os.makedirs(args.out, exist_ok=True)
writer = SummaryWriter(f"runs/sasrec_{args.tag}")


# ---------------------------------------------------------------- Séquences
def sequences(*parts):
    """Concatène, utilisateur par utilisateur, des paires (u, i) déjà triées par date."""
    seqs = [[] for _ in range(U)]
    for us, its in parts:
        for u, i in zip(us.tolist(), its.tolist()):
            seqs[u].append(i)
    return seqs


def left_pad(seqs, length):
    """(U, length) : les `length` derniers films de chaque séquence, complétés à gauche par des 0."""
    out = torch.zeros(len(seqs), length, dtype=torch.long)
    for u, s in enumerate(seqs):
        s = s[-length:]
        if s:
            out[u, length - len(s):] = torch.tensor(s)
    return out.to(device)


train_seqs = sequences((data["train_u"], data["train_i"]))
full_train = left_pad(train_seqs, L + 1)                      # entrée = [:, :-1], cible = [:, 1:]
# Entrées d'évaluation : l'historique connu au moment de la cible
val_inputs = left_pad(train_seqs, L)
# Ordre chronologique : la cible de validation suit l'entraînement et, pour la coupure globale, c'est
# le premier film après T_val, donc avant les autres films vus entre T_val et T_test
test_seqs = sequences((data["train_u"], data["train_i"]), (data["val_u"], data["val_i"]),
                      (data["gap_u"], data["gap_i"]))
test_inputs = left_pad(test_seqs, L)
train_users = torch.nonzero((full_train > 0).sum(1) >= 2).flatten()


# ---------------------------------------------------------------- Modèle
class SASRec(nn.Module):
    def __init__(self, n_items, d=64, max_len=200, n_layers=2, n_heads=2, dropout=0.2):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)       # 0 = remplissage
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d),
                                             enable_nested_tensor=False)
        # Init. N(0, 1) par défaut : logits h · e de l'ordre de d, perte initiale très grande
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def hidden(self, seq):                                    # seq : (B, L), 0 = remplissage à gauche
        Lq = seq.size(1)
        x = self.drop(self.item(seq) + self.pos(torch.arange(Lq, device=seq.device)))
        causal = torch.triu(torch.ones(Lq, Lq, dtype=torch.bool, device=seq.device), 1)
        pad = (seq == 0) if args.padding_mask else None       # question 5.3
        return self.encoder(x, mask=causal, src_key_padding_mask=pad)   # (B, L, d)

    def forward(self, seq):
        return self.hidden(seq) @ self.item.weight.T          # (B, L, n_items + 1)


model = SASRec(I, args.dim, L, args.layers, args.heads, args.dropout).to(device)
opt = torch.optim.Adam(model.parameters(), lr=args.lr)
seen_val = seen_mask(data, "val")


def last_scores(inputs):
    def fn(u):
        return model.hidden(inputs[u])[:, -1] @ model.item.weight.T   # dernier pas = dernier film vu
    return fn


def shuffle_rows(seq):
    """Ablation : mélange l'ordre des films de chaque ligne, le remplissage restant à gauche."""
    keys = torch.rand(seq.shape, device=seq.device).masked_fill(seq == 0, -1.0)
    return seq.gather(1, keys.argsort(dim=1))


t_start, best = time.time(), (-1.0, 0, None)
g = torch.Generator(device=device).manual_seed(args.seed)
for epoch in range(1, args.epochs + 1):
    model.train()
    t0, run, nan_steps = time.time(), 0.0, 0
    perm = train_users[torch.randperm(len(train_users), device=device, generator=g)]
    n_batches = (len(perm) + args.batch_size - 1) // args.batch_size
    for b in range(n_batches):
        seq = full_train[perm[b * args.batch_size:(b + 1) * args.batch_size]]
        if args.shuffle_train:
            seq = shuffle_rows(seq)
        logits = model(seq[:, :-1])                           # cible : l'article suivant
        loss = F.cross_entropy(logits.flatten(0, 1), seq[:, 1:].flatten(), ignore_index=0)
        if not torch.isfinite(loss):
            nan_steps += 1
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += loss.item()
    writer.add_scalar("train/loss", run / n_batches, epoch)
    msg = f"époque {epoch:3d} perte {run / n_batches:.4f} {time.time() - t0:.1f} s"
    if nan_steps:
        msg += f" ({nan_steps} pas avec une perte non finie)"
    if epoch % args.eval_every == 0 or epoch == args.epochs:
        model.eval()
        ev = evaluate(last_scores(val_inputs), seen_val, data["val_u"], data["val_i"], topk_lists=0)
        writer.add_scalar("val/NDCG@10", ev["NDCG@10"], epoch)
        msg += f" NDCG@10 val {ev['NDCG@10']:.4f}"
        if ev["NDCG@10"] > best[0]:
            best = (ev["NDCG@10"], epoch, copy.deepcopy(model.state_dict()))
    print(msg, flush=True)
    if (time.time() - t_start) / 60 > args.max_minutes:
        print("arrêt : budget de temps atteint")
        break

if best[2] is not None:
    model.load_state_dict(best[2])
model.eval()
extra = dict(loss="ce-full", shuffle=int(args.shuffle_train), padding_mask=int(args.padding_mask),
             dim=args.dim, max_len=L, seed=args.seed, best_epoch=best[1], NDCG10_val=round(best[0], 4),
             train_min=round((time.time() - t_start) / 60, 2))
row, _ = full_report(args.tag, "sasrec", data, last_scores(test_inputs), extra=extra,
                     csv_path="results_sasrec.csv")
print(row)
if args.split == "llo":
    with torch.no_grad():
        phi = torch.cat([model.hidden(test_inputs[s:s + 512])[:, -1] for s in range(0, U, 512)])
    torch.save({"user_emb": phi.cpu(), "item_emb": model.item.weight.detach().cpu(), "args": vars(args)},
               f"{args.out}/sasrec_{args.tag}.pt")
writer.close()