"""TP8 : code commun (graines, données, modèle Two-Tower, évaluation, popularité)."""
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DATA_DIR = os.environ.get("TP8_DATA", "./data")
KS = (10, 20)


# ---------------------------------------------------------------- Reproductibilité
def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # fixe aussi la graine de tous les GPU


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def append_csv(path: str, row: dict) -> None:
    """Ajoute une ligne à un fichier results_*.csv (en-tête écrit à la création)."""
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


# ---------------------------------------------------------------- Données
def load_split(split: str = "llo", device=None) -> dict:
    """Charge data/ml1m_<split>.pt (exercice 1) ; les tenseurs sont copiés sur device."""
    d = torch.load(os.path.join(DATA_DIR, f"ml1m_{split}.pt"), weights_only=True)
    device = device or get_device()
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in d.items()}


def seen_mask(data: dict, stage: str) -> torch.Tensor:
    """(n_users, n_items + 1) booléens : films déjà vus avant la cible de validation ou de test.

    Validation : l'entraînement. Test : l'entraînement, la cible de validation et, pour la coupure
    globale, les films vus entre T_val et T_test. La colonne 0 (remplissage) est toujours masquée."""
    U, I = data["n_users"], data["n_items"]
    seen = torch.zeros(U, I + 1, dtype=torch.bool, device=data["train_u"].device)
    seen[data["train_u"], data["train_i"]] = True
    if stage == "test":
        seen[data["val_u"], data["val_i"]] = True
        seen[data["gap_u"], data["gap_i"]] = True
    seen[:, 0] = True
    return seen


def item_counts(data: dict) -> torch.Tensor:
    """Nombre d'interactions d'entraînement de chaque film (indice 0 : remplissage, 0)."""
    return torch.bincount(data["train_i"], minlength=data["n_items"] + 1)


# ---------------------------------------------------------------- Modèle
class TwoTower(nn.Module):
    """Deux tours : identifiant (+ features éventuelles) -> MLP -> vecteur normalisé.

    Sans features, chaque tour se réduit à une table d'embeddings : c'est une factorisation
    matricielle sur des vecteurs normalisés (score = cosinus / τ)."""

    def __init__(self, n_users, n_items, dim=64, user_feats=None, item_feats=None, tau=0.1):
        super().__init__()
        self.tau = tau
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        # Les vecteurs sont normalisés : seule leur direction compte. Avec Adam, un pas a une taille
        # fixe ; des embeddings de petite norme tournent donc plus vite (init. N(0, 1) trop lente).
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        with torch.no_grad():
            self.item_emb.weight[0].zero_()
        self.use_feats = user_feats is not None
        if self.use_feats:
            self.register_buffer("uf", user_feats)
            self.register_buffer("if_", item_feats)
            self.user_mlp = nn.Sequential(nn.Linear(dim + user_feats.size(1), 128), nn.ReLU(), nn.Linear(128, dim))
            self.item_mlp = nn.Sequential(nn.Linear(dim + item_feats.size(1), 128), nn.ReLU(), nn.Linear(128, dim))

    def user(self, u):
        x = self.user_emb(u)
        if self.use_feats:
            x = self.user_mlp(torch.cat([x, self.uf[u]], dim=-1))
        return F.normalize(x, dim=-1)

    def item(self, i):
        x = self.item_emb(i)
        if self.use_feats:
            x = self.item_mlp(torch.cat([x, self.if_[i]], dim=-1))
        return F.normalize(x, dim=-1)

    def score(self, u, i):
        """Logit s(u, i) = φ̂(u) · ψ̂(i) / τ, pour des paires (u, i) de même taille."""
        return (self.user(u) * self.item(i)).sum(-1) / self.tau

    @torch.no_grad()
    def all_embeddings(self, n_users, n_items):
        """φ̂(u) pour tous les utilisateurs et ψ̂(i) pour tous les films (ligne 0 : remplissage)."""
        dev = self.user_emb.weight.device
        return self.user(torch.arange(n_users, device=dev)), self.item(torch.arange(n_items + 1, device=dev))


# ---------------------------------------------------------------- Évaluation
@torch.no_grad()
def rank_of_target(scores, seen, target, ties="pessimistic"):
    """Rang (0 = en tête) du film cible parmi les films non vus, pour un bloc d'utilisateurs.

    scores, seen : (b, n_items + 1) ; target : (b,). Les ex aequo comptent contre le modèle."""
    scores = scores.masked_fill(seen, float("-inf"))              # filtrer les films déjà vus
    t = scores.gather(1, target[:, None])                         # score du film cible
    if ties == "pessimistic":
        rank = (scores >= t).sum(1) - 1                           # la cible se compte elle-même
    else:
        rank = (scores > t).sum(1)                                # optimiste : ex aequo ignorés
    # Un score NaN rend toutes les comparaisons fausses : sans ce garde-fou, la cible serait en tête
    return torch.where(torch.isfinite(t[:, 0]), rank, torch.full_like(rank, scores.size(1)))


@torch.no_grad()
def evaluate(score_fn, seen, users, targets, ks=KS, ties="pessimistic", filter_seen=True,
             n_neg=None, chunk=1024, seed=0, topk_lists=10):
    """Recall@k (= HR@k : un seul film pertinent par utilisateur) et NDCG@k sur tout le catalogue.

    score_fn(u) -> (b, n_items + 1). Avec n_neg, classement contre n_neg films non vus tirés
    uniformément (protocole « échantillonné »). Renvoie aussi les listes top-k recommandées."""
    g = torch.Generator(device=seen.device).manual_seed(seed)
    ranks, lists = [], []
    for s in range(0, len(users), chunk):
        u, t = users[s:s + chunk], targets[s:s + chunk]
        sc = score_fn(u).float()
        sn = seen[u].clone() if filter_seen else torch.zeros_like(seen[u])
        sn[:, 0] = True                                           # jamais le remplissage
        if n_neg is not None:
            # Tirage sans remise de n_neg films non vus, différents de la cible : on garde les n_neg
            # plus grands nombres aléatoires parmi les films autorisés, et on masque tout le reste.
            r = torch.rand(sc.shape, generator=g, device=sc.device)
            allowed = ~seen[u]
            allowed[torch.arange(len(u)), t] = False
            r = r.masked_fill(~allowed, -1.0)
            keep = torch.zeros_like(allowed)
            keep.scatter_(1, r.topk(n_neg, dim=1).indices, True)
            keep[torch.arange(len(u)), t] = True
            sn = ~keep
        ranks.append(rank_of_target(sc, sn, t, ties))
        if topk_lists and n_neg is None:
            lists.append(sc.masked_fill(sn, float("-inf")).topk(topk_lists, dim=1).indices)
    rank = torch.cat(ranks)
    out = {}
    for k in ks:
        hit = (rank < k).float()
        out[f"R@{k}"] = hit.mean().item()
        out[f"NDCG@{k}"] = (hit / torch.log2(rank.float() + 2)).mean().item()
    out["rank"] = rank
    out["lists"] = torch.cat(lists) if lists else None
    return out


# ---------------------------------------------------------------- Popularité
def popularity_groups(data: dict, frac_popular: float = 0.2, frac_group: float = 0.2) -> dict:
    """Films populaires (les 20 % les plus vus) et groupes d'utilisateurs d'Abdollahpouri et al. (2019).

    π(i) = interactions de i / nombre d'utilisateurs. Groupes selon la part de films populaires du
    profil d'entraînement : niche (20 % les plus bas), blockbuster (20 % les plus hauts), divers."""
    cnt = item_counts(data).float()
    pi = cnt / data["n_users"]
    n_pop = int(np.ceil(frac_popular * data["n_items"]))
    popular = torch.zeros_like(cnt, dtype=torch.bool)
    popular[cnt[1:].argsort(descending=True)[:n_pop] + 1] = True
    U = data["n_users"]
    prof_len = torch.bincount(data["train_u"], minlength=U).float().clamp(min=1)
    ratio = torch.bincount(data["train_u"], weights=popular[data["train_i"]].float(), minlength=U) / prof_len
    prof_pop = torch.bincount(data["train_u"], weights=pi[data["train_i"]], minlength=U) / prof_len
    order = ratio.argsort()
    group = torch.full((U,), 1, dtype=torch.long, device=ratio.device)   # 0 niche, 1 divers, 2 blockbuster
    n_g = int(frac_group * U)
    group[order[:n_g]] = 0
    group[order[-n_g:]] = 2
    return dict(pi=pi, popular=popular, group=group, prof_pop=prof_pop)


def popularity_metrics(lists, users, pg, n_items):
    """Popularité moyenne, couverture, part de films populaires et ΔGAP par groupe, pour des listes top-k."""
    pi_rec = pg["pi"][lists]                                      # (n, k)
    out = {"avg_pop": pi_rec.mean().item(),
           "coverage": torch.unique(lists).numel() / n_items,
           "pct_popular": pg["popular"][lists].float().mean().item()}
    gap_r = pi_rec.mean(1)
    for g, name in enumerate(("N", "D", "B")):
        m = pg["group"][users] == g
        out[f"dGAP_{name}"] = float("nan")                        # colonnes fixes dans le CSV
        if m.any():
            gp = pg["prof_pop"][users[m]].mean()
            out[f"dGAP_{name}"] = ((gap_r[m].mean() - gp) / gp).item()
    return out


def results_row(tag, model, data, ev_full, ev_s100, pop, extra=None):
    """Ligne commune à tous les fichiers results_*.csv."""
    row = dict(tag=tag, model=model, split=data["split"])
    row.update(extra or {})
    row.update({k: round(v, 4) for k, v in ev_full.items() if k.startswith(("R@", "NDCG"))})
    row["HR@10_s100"] = round(ev_s100["R@10"], 4)
    row.update({k: round(v, 4) for k, v in pop.items()})
    return row


def full_report(tag, model_name, data, score_fn, extra=None, csv_path=None):
    """Évalue sur le test (tout le catalogue et 100 négatifs) et calcule les métriques de popularité."""
    seen = seen_mask(data, "test")
    users, targets = data["test_u"], data["test_i"]
    ev = evaluate(score_fn, seen, users, targets)
    ev_s = evaluate(score_fn, seen, users, targets, n_neg=100)
    pg = popularity_groups(data)
    pop = popularity_metrics(ev["lists"], users, pg, data["n_items"])
    tail = ~pg["popular"][targets]                                # cible hors des 20 % les plus vus
    pop["R@20_tail"] = (ev["rank"][tail] < 20).float().mean().item() if tail.any() else float("nan")
    row = results_row(tag, model_name, data, ev, ev_s, pop, extra)
    if csv_path:
        append_csv(csv_path, row)
    return row, ev