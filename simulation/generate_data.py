"""
generate_data.py
================

Generateur de donnees d'entrainement pour la prediction d'arbres :
arbre aleatoire  ->  alignement simule avec AliSim (IQ-TREE 2)  ->  vecteurs
HOP, OLA et Phylo2Vec (module tree_encodings).

Tout est enregistre dans un seul fichier .npz :

    X              uint8   (N, n, L)    alignements, une ligne par taxon dans
                                        l'ordre de `taxa` (ADN : A=0 C=1 G=2
                                        T=3, autre/gap=4)
    y_hop          int16   (N, 2n)      vecteurs HOP
    y_ola          int16   (N, n-1)     vecteurs OLA
    y_p2v          int16   (N, n-1)     vecteurs Phylo2Vec
    bl_hop, bl_ola, bl_p2v
                   float32 (N, 2n-1)    longueurs de branches (convention du README)
    newick         str     (N,)         arbre cible (apres enracinement)
    newick_sim     str     (N,)         arbre utilise par AliSim
    taxa           str     (n,)         ordre des taxons
    alphabet       str                  caracteres codes 0, 1, 2, ...
    metadata       str                  parametres de generation (JSON)

Exemple :
    python generate_data.py --n-taxa 8 --n-samples 1000 --length 1000 \\
        --model JC --out data/train_n8.npz --seed 1

Lecture :
    from generate_data import load_dataset, one_hot
    d = load_dataset("data/train_n8.npz")
    X = one_hot(d["X"], n_states=4)        # (N, n, L, 4)
    y = d["y_ola"]

Pre-requis : numpy et IQ-TREE 2 (ou 3), qui contient AliSim.
    conda install -c bioconda iqtree     ou     http://www.iqtree.org/#download
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence

import numpy as np

# tree_encodings.py peut etre dans le meme dossier que ce script, ou dans un
# dossier "encoding" voisin (ex. projet/encoding/ et projet/simulation/).
_here = os.path.dirname(os.path.abspath(__file__))
for _d in (_here, os.path.join(_here, "..", "encoding"), os.path.join(_here, "encoding"),
           os.path.join(_here, "..")):
    if os.path.isfile(os.path.join(_d, "tree_encodings.py")):
        sys.path.insert(0, os.path.abspath(_d))
        break

from tree_encodings import Node, decode, encode, postorder, reroot_on_leaf, write_newick

ALPHABETS = {
    "DNA": "ACGT",
    "AA": "ARNDCQEGHILKMFPSTWYV",
}


# ---------------------------------------------------------------------------
# 1. Arbres aleatoires
# ---------------------------------------------------------------------------

def parse_distribution(spec: str):
    """'exp:0.1' (exponentielle de moyenne 0.1), 'uniform:0.01,0.5',
    'lognormal:-2.5,0.5' (mu, sigma du log) ou 'fixed:0.1'."""
    name, _, params = spec.partition(":")
    vals = [float(x) for x in params.split(",")] if params else []
    name = name.lower()
    if name == "exp" and len(vals) == 1:
        return lambda rng: rng.expovariate(1.0 / vals[0])
    if name == "uniform" and len(vals) == 2:
        return lambda rng: rng.uniform(vals[0], vals[1])
    if name == "lognormal" and len(vals) == 2:
        return lambda rng: rng.lognormvariate(vals[0], vals[1])
    if name == "fixed" and len(vals) == 1:
        return lambda rng: vals[0]
    raise ValueError(f"Distribution inconnue {spec!r} "
                     "(exemples : exp:0.1, uniform:0.01,0.5, lognormal:-2.5,0.5, fixed:0.1).")


def random_tree(taxa: Sequence[str], rng: random.Random, topology: str, branch_length) -> Node:
    """Arbre binaire enracine aleatoire.

    topology="yule"    : fusions aleatoires de paires de lignees (loi de
                         Yule-Harding, arbres plutot equilibres) ;
    topology="uniform" : toutes les topologies enracinees equiprobables
                         (on tire un vecteur OLA uniforme et on le decode).
    Les longueurs de branches sont tirees independamment avec `branch_length`.
    """
    n = len(taxa)
    if topology == "uniform":
        a = [rng.randint(-i + 1, i - 1) for i in range(1, n)]
        root = decode(a, "ola", taxa=list(taxa), as_tree=True)
    elif topology == "yule":
        pool = [Node(name=t) for t in taxa]
        while len(pool) > 1:
            i, j = rng.sample(range(len(pool)), 2)
            p = Node()
            p.add_child(pool[i])
            p.add_child(pool[j])
            pool = [x for k, x in enumerate(pool) if k not in (i, j)] + [p]
        root = pool[0]
    else:
        raise ValueError("topology doit valoir 'yule' ou 'uniform'.")
    for u in postorder(root):
        u.length = None if u is root else branch_length(rng)
    return root


# ---------------------------------------------------------------------------
# 2. AliSim
# ---------------------------------------------------------------------------

def find_iqtree(path: Optional[str] = None) -> str:
    if path:
        if shutil.which(path) or os.path.isfile(path):
            return shutil.which(path) or path
        raise FileNotFoundError(f"IQ-TREE introuvable : {path}")
    for name in ("iqtree2", "iqtree3", "iqtree"):
        found = shutil.which(name)
        if found:
            return found
    raise FileNotFoundError(
        "IQ-TREE (qui contient AliSim) est introuvable dans le PATH. Installez-le "
        "(conda install -c bioconda iqtree, ou http://www.iqtree.org/#download) "
        "ou donnez son chemin avec --iqtree.")


def iqtree_version(iqtree: str) -> str:
    try:
        out = subprocess.run([iqtree, "--version"], capture_output=True, text=True, timeout=30).stdout
        return out.strip().splitlines()[0]
    except Exception:
        return "inconnue"


def read_fasta(path: str) -> Dict[str, str]:
    seqs: Dict[str, List[str]] = {}
    name = None
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                seqs[name] = []
            elif name is not None:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def run_alisim(iqtree: str, newick: str, model: str, length: int, seed: int,
               seqtype: str, workdir: str, extra: Sequence[str] = ()) -> Dict[str, str]:
    tree_file = os.path.join(workdir, "tree.nwk")
    prefix = os.path.join(workdir, "aln")
    with open(tree_file, "w") as f:
        f.write(newick + "\n")
    cmd = [iqtree, "--alisim", prefix, "-t", tree_file, "-m", model, "--length", str(length),
           "--seqtype", seqtype, "-af", "fasta", "--seed", str(seed), "-redo", *extra]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=workdir)
    out = prefix + ".fa"
    if res.returncode != 0 or not os.path.exists(out):
        tail = "\n".join((res.stdout + res.stderr).strip().splitlines()[-15:])
        raise RuntimeError(f"AliSim a echoue (commande : {' '.join(cmd)})\n{tail}")
    seqs = read_fasta(out)
    for fname in os.listdir(workdir):
        os.remove(os.path.join(workdir, fname))
    return seqs


# ---------------------------------------------------------------------------
# 3. Generation d'un exemple et d'un jeu de donnees
# ---------------------------------------------------------------------------

def make_sample(i: int, cfg: dict) -> dict:
    """Genere l'exemple numero i (deterministe pour une graine donnee)."""
    rng = random.Random(cfg["seed"] * 1_000_003 + i)
    taxa = cfg["taxa"]
    tree = random_tree(taxa, rng, cfg["topology"], parse_distribution(cfg["branch_lengths"]))
    nwk_sim = write_newick(tree)

    with tempfile.TemporaryDirectory(prefix="alisim_") as wd:
        seqs = run_alisim(cfg["iqtree"], nwk_sim, cfg["model"], cfg["length"],
                          seed=rng.randint(1, 2**31 - 1), seqtype=cfg["seqtype"],
                          workdir=wd, extra=cfg["alisim_args"])

    lookup = np.full(256, len(cfg["alphabet"]), dtype=np.uint8)
    for k, ch in enumerate(cfg["alphabet"]):
        lookup[ord(ch)] = lookup[ord(ch.lower())] = k
    X = np.stack([lookup[np.frombuffer(seqs[t].encode("ascii"), dtype=np.uint8)] for t in taxa])

    target = reroot_on_leaf(tree, taxa[0]) if cfg["rooting"] == "taxon0" else tree
    nwk = write_newick(target)
    out = {"X": X, "newick": nwk, "newick_sim": nwk_sim}
    for m in ("hop", "ola", "p2v"):
        v, bl, _ = encode(nwk, m, taxa)
        out["y_" + m] = np.asarray(v, dtype=np.int16)
        out["bl_" + m] = np.asarray(bl, dtype=np.float32)
    return out


def _make_sample_star(args):
    return make_sample(*args)


def generate(n_taxa: int, n_samples: int, length: int, out: str, model: str = "JC",
             topology: str = "yule", branch_lengths: str = "exp:0.1", rooting: str = "taxon0",
             seqtype: str = "DNA", seed: int = 1, workers: int = 1,
             iqtree: Optional[str] = None, alisim_args: Sequence[str] = (),
             taxa: Optional[Sequence[str]] = None, verbose: bool = True) -> str:
    if n_taxa < 3:
        raise ValueError("Il faut au moins 3 taxons.")
    if rooting not in ("taxon0", "true"):
        raise ValueError("rooting doit valoir 'taxon0' ou 'true'.")
    seqtype = seqtype.upper()
    if seqtype not in ALPHABETS:
        raise ValueError(f"seqtype doit etre l'un de {sorted(ALPHABETS)}.")
    parse_distribution(branch_lengths)  # verification immediate
    iq = find_iqtree(iqtree)
    taxa = list(taxa) if taxa else [f"T{k}" for k in range(n_taxa)]
    cfg = dict(taxa=taxa, topology=topology, branch_lengths=branch_lengths, iqtree=iq,
               model=model, length=length, seqtype=seqtype, alphabet=ALPHABETS[seqtype],
               rooting=rooting, seed=seed, alisim_args=list(alisim_args))

    samples = []
    jobs = [(i, cfg) for i in range(n_samples)]
    step = max(1, n_samples // 20)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for k, s in enumerate(ex.map(_make_sample_star, jobs, chunksize=16)):
                samples.append(s)
                if verbose and (k + 1) % step == 0:
                    print(f"  {k + 1}/{n_samples}", file=sys.stderr)
    else:
        for k, job in enumerate(jobs):
            samples.append(_make_sample_star(job))
            if verbose and (k + 1) % step == 0:
                print(f"  {k + 1}/{n_samples}", file=sys.stderr)

    lengths = {s["X"].shape[1] for s in samples}
    if len(lengths) != 1:
        raise RuntimeError(f"Longueurs d'alignement differentes : {sorted(lengths)} "
                           "(modele avec indels ?). Ce generateur suppose des alignements sans indels.")
    meta = dict(n_taxa=n_taxa, n_samples=n_samples, length=length, model=model,
                topology=topology, branch_lengths=branch_lengths, rooting=rooting,
                seqtype=seqtype, seed=seed, alisim_args=list(alisim_args),
                iqtree=iqtree_version(iq), date=datetime.datetime.now().isoformat(timespec="seconds"))
    arrays = {k: np.stack([s[k] for s in samples]) for k in
              ("X", "y_hop", "y_ola", "y_p2v", "bl_hop", "bl_ola", "bl_p2v")}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez_compressed(
        out, **arrays,
        newick=np.array([s["newick"] for s in samples]),
        newick_sim=np.array([s["newick_sim"] for s in samples]),
        taxa=np.array(taxa), alphabet=np.array(ALPHABETS[seqtype]),
        metadata=np.array(json.dumps(meta)))
    if verbose:
        print(f"{n_samples} exemples enregistres dans {out}", file=sys.stderr)
    return out


# ---------------------------------------------------------------------------
# 4. Lecture
# ---------------------------------------------------------------------------

def load_dataset(path: str) -> dict:
    """Charge un fichier .npz produit par generate(). `metadata` est decode en dict."""
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    d["metadata"] = json.loads(str(d["metadata"]))
    d["taxa"] = [str(t) for t in d["taxa"]]
    d["alphabet"] = str(d["alphabet"])
    return d


def one_hot(X: np.ndarray, n_states: int = 4) -> np.ndarray:
    """Encodage one-hot : (..., L) -> (..., L, n_states). Les gaps et
    caracteres inconnus (valeur n_states) deviennent un vecteur de zeros."""
    eye = np.vstack([np.eye(n_states, dtype=np.float32), np.zeros((1, n_states), dtype=np.float32)])
    return eye[X]


# ---------------------------------------------------------------------------
# 5. Ligne de commande
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Simule des alignements (AliSim) sur des arbres aleatoires "
                                            "et enregistre les encodages HOP, OLA et Phylo2Vec.")
    p.add_argument("--n-taxa", type=int, required=True, help="nombre de taxons n")
    p.add_argument("--n-samples", type=int, required=True, help="nombre d'exemples")
    p.add_argument("--length", type=int, default=1000, help="longueur des alignements (defaut 1000)")
    p.add_argument("--out", required=True, help="fichier de sortie .npz")
    p.add_argument("--model", default="JC", help="modele de substitution AliSim, ex. JC, HKY, GTR+G4 (defaut JC)")
    p.add_argument("--topology", choices=["yule", "uniform"], default="yule",
                   help="loi des topologies (defaut yule)")
    p.add_argument("--branch-lengths", default="exp:0.1",
                   help="loi des longueurs de branches : exp:MOY, uniform:A,B, lognormal:MU,SIGMA, fixed:X "
                        "(defaut exp:0.1)")
    p.add_argument("--rooting", choices=["taxon0", "true"], default="taxon0",
                   help="taxon0 : arbre cible enracine sur le premier taxon (defaut) ; "
                        "true : racine de l'arbre simule")
    p.add_argument("--seqtype", choices=sorted(ALPHABETS), default="DNA")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--workers", type=int, default=1, help="processus en parallele")
    p.add_argument("--iqtree", default=None, help="chemin vers iqtree2 (sinon cherche dans le PATH)")
    p.add_argument("--alisim-args", default="", help="options supplementaires passees a AliSim, entre guillemets")
    a = p.parse_args(argv)
    generate(a.n_taxa, a.n_samples, a.length, a.out, model=a.model, topology=a.topology,
             branch_lengths=a.branch_lengths, rooting=a.rooting, seqtype=a.seqtype, seed=a.seed,
             workers=a.workers, iqtree=a.iqtree, alisim_args=a.alisim_args.split())
    return 0


if __name__ == "__main__":
    sys.exit(main())