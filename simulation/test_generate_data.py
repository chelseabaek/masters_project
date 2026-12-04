"""Tests de generate_data.py.  Lancer :  python test_generate_data.py  (ou pytest)

Les tests qui appellent AliSim sont sautes si IQ-TREE n'est pas installe.
"""

import os
import random
import shutil
import sys
import tempfile

# tree_encodings.py peut etre dans le meme dossier que ce script, ou dans un
# dossier "encoding" voisin (ex. projet/encoding/ et projet/simulation/).
_here = os.path.dirname(os.path.abspath(__file__))
for _d in (_here, os.path.join(_here, "..", "encoding"), os.path.join(_here, "encoding"),
           os.path.join(_here, "..")):
    if os.path.isfile(os.path.join(_d, "tree_encodings.py")):
        sys.path.insert(0, os.path.abspath(_d))
        break

from generate_data import (
    find_iqtree, generate, load_dataset, one_hot, parse_distribution, random_tree, reroot_on_leaf,
)
from tree_encodings import clades, decode, is_valid, parse_newick, same_topology, write_newick


def has_iqtree():
    try:
        find_iqtree()
        return True
    except FileNotFoundError:
        return False


def unrooted_splits(nwk, taxa):
    """Bipartitions d'un arbre (pour comparer des arbres non enracines)."""
    all_taxa = frozenset(taxa)
    out = set()
    for c in clades(nwk):
        if 1 < len(c) < len(taxa) - 1:
            out.add(min(c, all_taxa - c, key=sorted))
    return out


def test_reroot_garde_l_arbre_non_enracine():
    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(3, 25)
        taxa = [f"T{k}" for k in range(n)]
        tree = random_tree(taxa, rng, rng.choice(["yule", "uniform"]), parse_distribution("exp:0.1"))
        nwk = write_newick(tree)
        rer = write_newick(reroot_on_leaf(parse_newick(nwk), "T0"))
        assert unrooted_splits(rer, taxa) == unrooted_splits(nwk, taxa)
        root = parse_newick(rer)
        assert len(root.children) == 2 and root.children[0].name == "T0"
        # longueur totale conservee
        tot = lambda t: sum(u.length or 0 for u in _nodes(parse_newick(t)))
        assert abs(tot(rer) - tot(nwk)) < 1e-6


def _nodes(root):
    out, st = [], [root]
    while st:
        u = st.pop()
        out.append(u)
        st.extend(u.children)
    return out


def test_distributions():
    rng = random.Random(1)
    assert parse_distribution("fixed:0.2")(rng) == 0.2
    assert 0.01 <= parse_distribution("uniform:0.01,0.5")(rng) <= 0.5
    assert parse_distribution("exp:0.1")(rng) > 0
    for bad in ["exp", "normal:0,1", "uniform:1"]:
        try:
            parse_distribution(bad)
            assert False, bad
        except ValueError:
            pass


def test_generation_alisim():
    if not has_iqtree():
        print("   (IQ-TREE absent : test saute)")
        return
    wd = tempfile.mkdtemp()
    try:
        out = generate(6, 30, 200, os.path.join(wd, "d.npz"), seed=5, workers=2, verbose=False)
        d = load_dataset(out)
        assert d["X"].shape == (30, 6, 200) and d["X"].max() <= 4
        assert d["y_hop"].shape == (30, 12) and d["y_ola"].shape == (30, 5)
        assert d["bl_p2v"].shape == (30, 11)
        assert one_hot(d["X"]).shape == (30, 6, 200, 4)
        for i in range(30):
            for m in ("hop", "ola", "p2v"):
                v = d["y_" + m][i].tolist()
                assert is_valid(v, m)
                assert same_topology(decode(v, m, taxa=d["taxa"]), d["newick"][i])
        # meme graine -> memes donnees
        out2 = generate(6, 30, 200, os.path.join(wd, "d2.npz"), seed=5, workers=1, verbose=False)
        d2 = load_dataset(out2)
        assert (d2["X"] == d["X"]).all() and (d2["y_ola"] == d["y_ola"]).all()
    finally:
        shutil.rmtree(wd)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name)
    print("Tous les tests passent.")