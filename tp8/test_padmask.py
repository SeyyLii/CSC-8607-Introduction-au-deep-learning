"""TP8 : une ligne d'attention entièrement masquée donne-t-elle NaN ? (question 5.3)

Séquence complétée à gauche + masque causal + src_key_padding_mask : la première position ne peut
voir aucune clé. Selon la version de PyTorch, l'appareil et le mode (entraînement ou évaluation, qui
peut emprunter un chemin rapide), la sortie vaut NaN, 0, ou autre chose. On teste tous les cas."""
import torch
import torch.nn as nn

torch.manual_seed(0)
d, L = 16, 6
seq = torch.tensor([[0, 0, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]])          # ligne 0 : deux remplissages à gauche
causal = torch.triu(torch.ones(L, L, dtype=torch.bool), 1)
print("torch", torch.__version__)
for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
    layer = nn.TransformerEncoderLayer(d, 2, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
    enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False).to(dev)
    x = torch.randn(2, L, d, device=dev)
    for mode in ("train", "eval"):
        getattr(enc, mode)()
        with torch.set_grad_enabled(mode == "train"):
            h = enc(x, mask=causal.to(dev), src_key_padding_mask=(seq == 0).to(dev))
        nan = torch.isnan(h)
        print(f"{dev:4s} {mode:5s} | NaN : {nan.any().item()} | positions NaN de la ligne 0 : "
              f"{nan[0].any(-1).nonzero().flatten().tolist()} | ligne 1 : {nan[1].any().item()} | "
              f"norme de la sortie en position 0 : {h[0, 0].norm().item():.3f}")