"""TP8 : fonctions de coût pour la recommandation (pointwise, pairwise, listwise)."""
import torch
import torch.nn.functional as F


def softmax_in_batch(u, v, item_ids, tau=0.1, log_q=None):
    """Softmax échantillonnée avec négatifs in-batch (InfoNCE utilisateur → film).

    u, v : (B, D) normalisés ; item_ids : (B,) films positifs ; log_q : (n_items + 1,) ou None."""
    logits = u @ v.T / tau                                      # (B, B) : s(u_b, i_j)
    if log_q is not None:
        logits = logits - log_q[item_ids][None, :]              # correction logQ : colonne j
    same = item_ids[:, None] == item_ids[None, :]               # même film dans deux lignes
    eye = torch.eye(len(u), dtype=torch.bool, device=u.device)
    logits = logits.masked_fill(same & ~eye, float("-inf"))     # pas de faux négatifs
    target = torch.arange(len(u), device=u.device)              # positif = diagonale
    return F.cross_entropy(logits, target)


def bce(s_pos, s_neg):
    """Pointwise : chaque film observé a l'étiquette 1, chaque film tiré au hasard l'étiquette 0."""
    logits = torch.cat([s_pos, s_neg])
    labels = torch.cat([torch.ones_like(s_pos), torch.zeros_like(s_neg)])
    return F.binary_cross_entropy_with_logits(logits, labels)


def bpr(s_pos, s_neg):
    """Pairwise (Rendle et al., 2009) : −ln σ(s_ui − s_uj) ; la régularisation est dans l'optimiseur."""
    return -F.logsigmoid(s_pos - s_neg).mean()