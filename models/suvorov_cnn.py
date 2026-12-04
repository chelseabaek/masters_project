"""
suvorov_cnn.py
==============

Replication du CNN de Suvorov, Hochuli & Schrider (2020), "Accurate inference
of tree topologies from multiple sequence alignments using deep learning",
Systematic Biology 69(2):221-233.

Le reseau classe un alignement de 4 sequences dans l'une des 3 topologies non
enracinees possibles :

    classe 0 : ((T0,T1),(T2,T3))
    classe 1 : ((T0,T2),(T1,T3))
    classe 2 : ((T0,T3),(T1,T2))

Architecture (section "CNN Architecture and Training" de l'article) :
  * 8 couches de convolution 2D, chacune suivie de ReLU, batch normalization,
    dropout 0.2 et average pooling.
      - couche 1 : 1024 filtres de taille 4 x 1 (une colonne de l'alignement
        a la fois), pas de pooling ;
      - couche 2 : 1024 filtres 1 x 2, pooling 1 x 4 ;
      - couches 3 a 8 : 128 filtres 1 x 2, poolings 1x4, 1x4, 1x2, 1x2, 1x1,
        puis aucun pour la derniere (pour 1000 sites, il reste 1 position).
  * une couche dense de 1024 neurones (ReLU, batch norm, dropout 0.2) ;
  * une sortie de 3 neurones (softmax, inclus dans la perte d'entropie croisee).
  * Adam, entropie croisee, minibatchs de 150 alignements, arret anticipe sur
    la perte de validation (amelioration < 0.001 pendant `patience` epoques).

Entree : comme dans l'article, chaque caractere est un nombre (ici A=0 C=1
G=2 T=3 gap=4, l'article utilise A=0 T=1 C=2 G=3) et l'alignement est une
"image" de 4 lignes x L colonnes a un canal. L'option --input onehot donne
plutot 4 canaux (un par nucleotide), ce qui est plus courant aujourd'hui.

Utilisation :
    # entrainement (et evaluation sur le jeu de test a la fin)
    python models\\suvorov_cnn.py train --train data\\suvorov_train.npz \\
        --test data\\suvorov_test.npz --out runs\\suvorov_jc

    # reprendre apres une interruption (meme commande + --resume)
    python models\\suvorov_cnn.py train ... --resume

    # evaluation d'un modele deja entraine
    python models\\suvorov_cnn.py evaluate --model runs\\suvorov_jc\\best_model.pt \\
        --test data\\suvorov_test.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# generate_data.py (et tree_encodings.py) peuvent etre dans des dossiers voisins
# (projet/models/, projet/simulation/, projet/encoding/).
_here = os.path.dirname(os.path.abspath(__file__))
for _d in (_here, os.path.join(_here, "..", "simulation"), os.path.join(_here, "simulation"),
           os.path.join(_here, "..")):
    if os.path.isfile(os.path.join(_d, "generate_data.py")):
        sys.path.insert(0, os.path.abspath(_d))
        break

from generate_data import load_dataset  # noqa: E402  (importe aussi tree_encodings)
from tree_encodings import clades  # noqa: E402

TOPOLOGIES = ["((T0,T1),(T2,T3))", "((T0,T2),(T1,T3))", "((T0,T3),(T1,T2))"]


# ---------------------------------------------------------------------------
# 1. Etiquettes : arbre a 4 taxons -> classe 0, 1 ou 2
# ---------------------------------------------------------------------------

def quartet_class(newick: str, taxa) -> int:
    """Numero de la topologie non enracinee d'un arbre a 4 taxons : on cherche
    le taxon groupe avec taxa[0] (taxa[1] -> 0, taxa[2] -> 1, taxa[3] -> 2)."""
    if len(taxa) != 4:
        raise ValueError("Ce modele ne traite que des arbres a 4 taxons.")
    first = taxa[0]
    for c in clades(newick):
        if len(c) == 2:
            pair = set(c)
            partner = (pair - {first}).pop() if first in pair else (set(taxa) - pair - {first}).pop()
            return taxa.index(partner) - 1
    raise ValueError(f"Arbre sans paire de taxons : {newick}")


def load_quartets(path: str):
    """Charge un fichier .npz et renvoie (X uint8 (N, 4, L), y int64 (N,), taxa)."""
    d = load_dataset(path)
    taxa = d["taxa"]
    y = np.array([quartet_class(str(t), taxa) for t in d["newick"]], dtype=np.int64)
    return d["X"], y, taxa, d["metadata"]


# ---------------------------------------------------------------------------
# 2. Modele
# ---------------------------------------------------------------------------

class SuvorovCNN(nn.Module):
    def __init__(self, n_taxa: int = 4, length: int = 1000, n_classes: int = 3,
                 filters1: int = 1024, filters: int = 128, dense: int = 1024,
                 dropout: float = 0.2, input_mode: str = "integer"):
        super().__init__()
        if input_mode not in ("integer", "onehot"):
            raise ValueError("input_mode doit valoir 'integer' ou 'onehot'.")
        self.config = dict(n_taxa=n_taxa, length=length, n_classes=n_classes, filters1=filters1,
                           filters=filters, dense=dense, dropout=dropout, input_mode=input_mode)
        self.input_mode = input_mode
        in_ch = 1 if input_mode == "integer" else 4

        # (canaux de sortie, taille du noyau, taille du pooling) pour les 8 couches
        spec = [(filters1, (n_taxa, 1), 1),
                (filters1, (1, 2), 4),
                (filters, (1, 2), 4),
                (filters, (1, 2), 4),
                (filters, (1, 2), 2),
                (filters, (1, 2), 2),
                (filters, (1, 2), 1),
                (filters, (1, 2), 1)]
        blocks = []
        for out_ch, kernel, pool in spec:
            blocks += [nn.Conv2d(in_ch, out_ch, kernel), nn.ReLU(), nn.BatchNorm2d(out_ch),
                       nn.Dropout(dropout)]
            if pool > 1:
                blocks.append(nn.AvgPool2d((1, pool)))
            in_ch = out_ch
        self.features = nn.Sequential(*blocks)

        # taille de sortie des convolutions (calculee avec un alignement factice)
        self.features.eval()
        with torch.no_grad():
            n_flat = self.features(torch.zeros(1, 1 if input_mode == "integer" else 4,
                                               n_taxa, length)).numel()
        self.features.train()
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_flat, dense), nn.ReLU(), nn.BatchNorm1d(dense), nn.Dropout(dropout),
            nn.Linear(dense, n_classes))

    def prepare(self, x_uint8: torch.Tensor) -> torch.Tensor:
        """(B, n, L) uint8 -> tenseur d'entree du reseau."""
        if self.input_mode == "integer":
            return x_uint8.float().unsqueeze(1)                  # (B, 1, n, L)
        oh = F.one_hot(x_uint8.long(), num_classes=5)[..., :4]   # gap -> vecteur nul
        return oh.permute(0, 3, 1, 2).float()                    # (B, 4, n, L)

    def forward(self, x_uint8: torch.Tensor) -> torch.Tensor:
        """Renvoie les logits (B, n_classes). Les probabilites sont softmax(logits)."""
        return self.classifier(self.features(self.prepare(x_uint8)))


# ---------------------------------------------------------------------------
# 3. Entrainement et evaluation
# ---------------------------------------------------------------------------

def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def batches(X, y, batch_size, shuffle, rng=None):
    idx = np.arange(len(X))
    if shuffle:
        rng.shuffle(idx)
    for s in range(0, len(idx), batch_size):
        b = idx[s:s + batch_size]
        yield torch.from_numpy(X[b]), torch.from_numpy(y[b])


@torch.no_grad()
def evaluate_arrays(model, X, y, device, batch_size=500):
    model.eval()
    total_loss, preds = 0.0, []
    for xb, yb in batches(X, y, batch_size, shuffle=False):
        logits = model(xb.to(device))
        total_loss += F.cross_entropy(logits, yb.to(device), reduction="sum").item()
        preds.append(logits.argmax(1).cpu().numpy())
    preds = np.concatenate(preds)
    conf = np.zeros((3, 3), dtype=int)
    for t, p in zip(y, preds):
        conf[t, p] += 1
    return {"loss": total_loss / len(y), "accuracy": float((preds == y).mean()),
            "confusion": conf.tolist(), "n": int(len(y))}


def train(args) -> int:
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)

    X, y, taxa, meta = load_quartets(args.train)
    if args.val:
        Xv, yv, _, _ = load_quartets(args.val)
    else:  # on garde une partie du jeu d'entrainement pour la validation
        perm = rng.permutation(len(X))
        n_val = max(1, int(round(args.val_fraction * len(X))))
        Xv, yv = X[perm[:n_val]], y[perm[:n_val]]
        X, y = X[perm[n_val:]], y[perm[n_val:]]
    n_taxa, length = X.shape[1], X.shape[2]

    model = SuvorovCNN(n_taxa, length, 3, args.filters1, args.filters, args.dense,
                       args.dropout, args.input).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_params = sum(p.numel() for p in model.parameters())
    os.makedirs(args.out, exist_ok=True)
    print(f"Appareil : {device}   Parametres : {n_params:,}")
    print(f"Entrainement : {len(X)} alignements   Validation : {len(Xv)}   "
          f"Taxons : {n_taxa}   Sites : {length}")
    print("Classes (entrainement) :", np.bincount(y, minlength=3).tolist())

    use_amp = args.amp and device.type == "cuda"
    if args.amp and not use_amp:
        print("--amp ignore : la precision mixte n'est utilisee que sur GPU (cuda).")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, wait, history, start = float("inf"), 0, [], 1
    best_path = os.path.join(args.out, "best_model.pt")
    last_path = os.path.join(args.out, "last_checkpoint.pt")
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({k: v for k, v in vars(args).items() if k != "func"}, f, indent=2)

    # Reprise apres une interruption (ex. deconnexion de Google Colab)
    if args.resume and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        rng.bit_generator.state = ck["rng_state"]
        torch.set_rng_state(ck["torch_rng_state"])
        best, wait, history, start = ck["best"], ck["wait"], ck["history"], ck["epoch"] + 1
        print(f"Reprise a l'epoque {start} (meilleure perte de validation : {best:.4f}).")
        if ck.get("stopped") or start > args.epochs:
            print("Cet entrainement etait deja termine.")
            start = args.epochs + 1
    elif args.resume:
        print("Aucun point de reprise trouve : nouvel entrainement.")

    for epoch in range(start, args.epochs + 1):
        model.train()
        t0, tot, correct, n = time.time(), 0.0, 0, 0
        for xb, yb in batches(X, y, args.batch_size, shuffle=True, rng=rng):
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * len(yb)
            correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        val = evaluate_arrays(model, Xv, yv, device)
        row = dict(epoch=epoch, train_loss=tot / n, train_acc=correct / n,
                   val_loss=val["loss"], val_acc=val["accuracy"], seconds=time.time() - t0)
        history.append(row)
        improved = val["loss"] < best - args.min_delta
        print(f"Epoque {epoch:3d}  perte {row['train_loss']:.4f}  exactitude {row['train_acc']:.3f}  |  "
              f"validation : perte {val['loss']:.4f}  exactitude {val['accuracy']:.3f}  "
              f"({row['seconds']:.0f} s){'  *' if improved else ''}", flush=True)
        if improved:
            best, wait = val["loss"], 0
            torch.save({"config": model.config, "state_dict": model.state_dict(),
                        "taxa": taxa, "train_metadata": meta, "epoch": epoch}, best_path)
        else:
            wait += 1
        stop = wait >= args.patience
        # historique et point de reprise a chaque epoque
        with open(os.path.join(args.out, "history.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(), "rng_state": rng.bit_generator.state,
                    "torch_rng_state": torch.get_rng_state(), "best": best, "wait": wait,
                    "history": history, "epoch": epoch, "stopped": stop}, last_path)
        if stop:
            print(f"Arret anticipe : pas d'amelioration depuis {args.patience} epoques.")
            break

    if not os.path.exists(best_path):
        print("Aucun modele enregistre.")
        return 1
    print(f"Meilleur modele : {best_path}")

    if args.test:
        res = evaluate(argparse.Namespace(model=best_path, test=args.test, device=args.device,
                                          threads=None))
        with open(os.path.join(args.out, "test_results.json"), "w") as f:
            json.dump(res, f, indent=2)
    return 0


def load_model(path: str, device) -> SuvorovCNN:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SuvorovCNN(**ckpt["config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def evaluate(args) -> dict:
    if getattr(args, "threads", None):
        torch.set_num_threads(args.threads)
    device = pick_device(args.device)
    model = load_model(args.model, device)
    X, y, _, meta = load_quartets(args.test)
    res = evaluate_arrays(model, X, y, device)
    print(f"\nTest ({res['n']} alignements, {meta.get('model', '?')}, "
          f"longueurs {meta.get('branch_lengths', '?')}) :")
    print(f"  exactitude topologique : {res['accuracy']:.4f}   perte : {res['loss']:.4f}")
    print("  matrice de confusion (lignes = vraie classe, colonnes = predite) :")
    for k, row in enumerate(res["confusion"]):
        print(f"    {TOPOLOGIES[k]:<20} {row}")
    return res


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="CNN de Suvorov et al. (2020) pour les quartets.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="entrainer le modele")
    t.add_argument("--train", required=True, help="fichier .npz d'entrainement (4 taxons)")
    t.add_argument("--val", help="fichier .npz de validation (sinon une partie de --train)")
    t.add_argument("--val-fraction", type=float, default=0.1)
    t.add_argument("--test", help="fichier .npz de test, evalue a la fin")
    t.add_argument("--out", required=True, help="dossier de sortie (modele, historique)")
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--batch-size", type=int, default=150)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--patience", type=int, default=10)
    t.add_argument("--min-delta", type=float, default=0.001)
    t.add_argument("--filters1", type=int, default=1024, help="filtres des couches 1 et 2 (article : 1024)")
    t.add_argument("--filters", type=int, default=128, help="filtres des couches 3 a 8 (article : 128)")
    t.add_argument("--dense", type=int, default=1024, help="neurones de la couche dense (article : 1024)")
    t.add_argument("--dropout", type=float, default=0.2)
    t.add_argument("--input", choices=["integer", "onehot"], default="integer")
    t.add_argument("--device", default="auto", help="auto, cpu, cuda ou mps")
    t.add_argument("--threads", type=int, default=None, help="nombre de threads CPU")
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--amp", action="store_true",
                   help="precision mixte (float16) sur GPU : plus rapide, surtout sur T4/V100/A100")
    t.add_argument("--resume", action="store_true",
                   help="reprendre depuis le dernier point de reprise du dossier --out")
    t.set_defaults(func=train)

    e = sub.add_parser("evaluate", help="evaluer un modele entraine")
    e.add_argument("--model", required=True)
    e.add_argument("--test", required=True)
    e.add_argument("--device", default="auto")
    e.add_argument("--threads", type=int, default=None)
    e.set_defaults(func=lambda a: (evaluate(a), 0)[1])

    a = p.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())