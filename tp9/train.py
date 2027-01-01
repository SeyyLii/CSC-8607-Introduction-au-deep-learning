"""TP9 : entraîne un modèle sur un pli (perte pinball, 9 quantiles) et prédit les fenêtres de test.

Usage : python train.py --model dlinear --fold 1 [--steps 2000] [--leak scaler|windows]
Écrit work/preds/<nom>_fold<k>.pt et une ligne dans results_train.csv."""
import argparse
import copy
import csv
import os
import time

import torch
from torch.utils.tensorboard import SummaryWriter

from data import (FOLDS, H, L, QUANTILES, fit_scaler, fold_bounds, get_device, load_series,
                  load_windows, sample_windows, seed_everything)
from metrics import pinball_loss, save_preds
from models import build_model, count_parameters

LR = {"dlinear": 1e-3, "lstm": 1e-3, "tcn": 1e-3, "patchtst": 5e-4}

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=list(LR), required=True)
ap.add_argument("--fold", type=int, choices=list(FOLDS), required=True)
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--eval-every", type=int, default=200)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-revin", action="store_true")
ap.add_argument("--leak", choices=["scaler", "windows"], default=None,
                help="expérience de l'exercice 4 : fuite volontaire (à ne jamais faire ailleurs)")
ap.add_argument("--tag", default="", help="suffixe du nom du modèle (ex. ref)")
args = ap.parse_args()

seed_everything(args.seed)
device = get_device()
name = (args.model + ("-norevin" if args.no_revin else "") + (f"-leak{args.leak}" if args.leak else "")
        + (f"-{args.tag}" if args.tag else ""))
if args.seed:
    name += f"-s{args.seed}"

# ---------------------------------------------------------------- Données du pli
y, ts, _ = load_series()
b = fold_bounds(ts, args.fold)
w = load_windows(args.fold)
scaler_end = len(y) if args.leak == "scaler" else b["train_end"]
sample_end = len(y) if args.leak == "windows" else b["train_end"]
mu, sd = fit_scaler(y, scaler_end)
yn = torch.from_numpy((y - mu) / sd).to(device)                # série normalisée (T, C)
mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd)


def normalize(ctx, client):
    return (ctx - mu_t[client, None]) / sd_t[client, None]


ctx_val = normalize(w["ctx_val"], w["client_val"]).to(device)
y_val = normalize(w["y_val"], w["client_val"]).to(device)
ctx_test = normalize(w["ctx_test"], w["client_test"]).to(device)

# ---------------------------------------------------------------- Modèle
K = len(QUANTILES)
alphas = QUANTILES.to(device)
model = build_model(args.model, L, H, K, revin=not args.no_revin).to(device)
n_params = count_parameters(model)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr or LR[args.model], weight_decay=1e-4)
writer = SummaryWriter(f"runs/{name}_fold{args.fold}")
print(f"{name} | pli {args.fold} | {n_params:,} paramètres | {device} | "
      f"{b['train_end']} h d'entraînement")


@torch.no_grad()
def predict(ctx, batch=1024):
    model.eval()
    out = torch.cat([model(ctx[i:i + batch]) for i in range(0, len(ctx), batch)])
    model.train()
    return out


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


# ---------------------------------------------------------------- Entraînement à budget fixe
gen = torch.Generator().manual_seed(args.seed)
best, best_step, best_state = float("inf"), 0, None
sync()
t0 = time.perf_counter()
for step in range(1, args.steps + 1):
    x, tgt = sample_windows(yn, sample_end, args.batch, gen)
    loss = pinball_loss(model(x), tgt, alphas).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    if step % 50 == 0:
        writer.add_scalar("train/pinball", loss.item(), step)
    if step % args.eval_every == 0 or step == args.steps:
        val = pinball_loss(predict(ctx_val), y_val, alphas).mean().item()
        writer.add_scalar("val/pinball", val, step)
        if val < best:
            best, best_step, best_state = val, step, copy.deepcopy(model.state_dict())
        print(f"pas {step:5d} | entraînement {loss.item():.4f} | validation {val:.4f}"
              f"{' *' if best_step == step else ''}", flush=True)
sync()
train_s = time.perf_counter() - t0
model.load_state_dict(best_state)                              # meilleur pas sur la validation

# ---------------------------------------------------------------- Prédiction des fenêtres de test
sync()
t0 = time.perf_counter()
q_n = predict(ctx_test)
sync()
infer_s = time.perf_counter() - t0
c = w["client_test"]
q_hat = q_n.cpu() * sd_t[c, None, None] + mu_t[c, None, None]  # retour en kW
dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
save_preds(name, w, q_hat, n_params=n_params, train_s=train_s, infer_s=infer_s,
           device=dev_name, seed=args.seed, best_step=best_step)
writer.close()

row = {"model": name, "fold": args.fold, "seed": args.seed, "n_params": n_params,
       "steps": args.steps, "best_step": best_step, "val_pinball": round(best, 5),
       "train_s": round(train_s, 1), "device": dev_name}
new = not os.path.exists("results_train.csv")
with open("results_train.csv", "a", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(row))
    if new:
        wr.writeheader()
    wr.writerow(row)
print(row)