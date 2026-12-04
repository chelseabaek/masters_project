"""
inspect_data.py
===============

Affiche le contenu d'un fichier .npz produit par generate_data.py.

    python simulation\\inspect_data.py data\\train_n8.npz
    python simulation\\inspect_data.py data\\train_n8.npz --example 5 --sites 80
"""

import argparse
import json

# generate_data doit etre importe en premier : il rend tree_encodings
# importable meme s'il se trouve dans le dossier voisin "encoding".
from generate_data import load_dataset
from tree_encodings import decode, same_topology


def main(argv=None):
    p = argparse.ArgumentParser(description="Affiche le contenu d'un jeu de donnees .npz.")
    p.add_argument("fichier", help="fichier .npz produit par generate_data.py")
    p.add_argument("--example", type=int, default=0, help="numero de l'exemple a afficher (defaut 0)")
    p.add_argument("--sites", type=int, default=60, help="nombre de sites de l'alignement a afficher (defaut 60)")
    a = p.parse_args(argv)

    d = load_dataset(a.fichier)
    n_samples, n_taxa, length = d["X"].shape

    print("=== Jeu de donnees ===")
    print(f"Fichier   : {a.fichier}")
    print(f"Exemples  : {n_samples}   Taxons : {n_taxa}   Longueur : {length}")
    print("Taxons    :", d["taxa"])
    print("Parametres de generation :")
    print(json.dumps(d["metadata"], indent=2, ensure_ascii=False))
    print("\nTableaux :")
    for k, v in d.items():
        if hasattr(v, "shape") and v.ndim > 0:
            print(f"  {k:<11} {str(v.shape):<20} {v.dtype}")

    i = a.example
    if not 0 <= i < n_samples:
        raise SystemExit(f"--example doit etre entre 0 et {n_samples - 1}.")
    print(f"\n=== Exemple {i} ===")
    print("Arbre cible :", d["newick"][i])
    for m, name in (("hop", "HOP"), ("ola", "OLA"), ("p2v", "Phylo2Vec")):
        v = d["y_" + m][i].tolist()
        back = decode(v, m, taxa=d["taxa"], branch_lengths=d["bl_" + m][i].tolist())
        ok = "ok" if same_topology(back, d["newick"][i]) else "DIFFERENT !"
        print(f"{name:<10} {v}   (decodage : {ok})")

    letters = d["alphabet"] + "-"
    print(f"\nAlignement ({min(a.sites, length)} premiers sites sur {length}) :")
    for name, row in zip(d["taxa"], d["X"][i]):
        print(f"  {name:<6} " + "".join(letters[c] for c in row[:a.sites]))


if __name__ == "__main__":
    main()