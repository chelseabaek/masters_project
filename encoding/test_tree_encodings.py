"""Tests de tree_encodings.py.  Lancer :  python test_tree_encodings.py  (ou pytest)"""

import itertools
import random

from tree_encodings import (
    Node, clades, decode, encode, is_valid, parse_newick, same_topology, validate,
    write_newick,
)


def double_factorial(k):
    return 1 if k <= 1 else k * double_factorial(k - 2)


def all_valid_vectors(method, n):
    if method == "ola":
        return itertools.product(*[range(-i + 1, i) for i in range(1, n)])
    if method == "p2v":
        return itertools.product(*[range(0, 2 * j + 1) for j in range(n - 1)])
    # HOP : on enumere les permutations du multiensemble {1,1,...,n,n}
    base = [i for i in range(1, n + 1) for _ in range(2)]
    return (p for p in set(itertools.permutations(base)) if is_valid(p, "hop"))


def random_tree(taxa, rng, lengths=True):
    """Arbre binaire enracine aleatoire (fusions aleatoires de sous-arbres)."""
    pool = [Node(name=t, length=round(rng.uniform(0.01, 1), 4) if lengths else None) for t in taxa]
    while len(pool) > 1:
        a, b = rng.sample(range(len(pool)), 2)
        p = Node(length=round(rng.uniform(0.01, 1), 4) if lengths else None)
        p.add_child(pool[a])
        p.add_child(pool[b])
        pool = [x for k, x in enumerate(pool) if k not in (a, b)] + [p]
    pool[0].length = None
    return pool[0]


def test_hop_exemple_article():
    # Figure 2 et tableau de decodage de Chauve et al. (2025)
    t = "((1,2),((3,4),5));"
    v, _, _ = encode(t, "hop")
    assert v == [1, 3, 2, 1, 2, 5, 4, 3, 4, 5]
    assert same_topology(decode(v, "hop"), t)
    # exemples valide / invalide donnes apres la definition 3.1
    assert is_valid([1, 3, 2, 1, 2, 4, 3, 4], "hop")
    assert not is_valid([1, 3, 1, 2, 4, 2, 3, 4], "hop")


def test_bijections_exhaustives():
    for method in ("hop", "ola", "p2v"):
        for n in range(2, 6 if method == "hop" else 8):
            vecs = list(all_valid_vectors(method, n))
            assert len(vecs) == double_factorial(2 * n - 3), (method, n, len(vecs))
            seen = set()
            for v in vecs:
                nwk = decode(v, method)
                key = frozenset(clades(nwk))
                assert key not in seen, (method, v)  # deux vecteurs -> deux arbres differents
                seen.add(key)
                taxa = [str(i + 1) for i in range(n)] if method == "hop" else [str(i) for i in range(n)]
                assert encode(nwk, method, taxa)[0] == list(v), (method, v)


def test_aller_retour_avec_longueurs():
    rng = random.Random(1)
    for _ in range(300):
        n = rng.randint(2, 40)
        taxa = [f"sp{k}" for k in range(n)]
        rng.shuffle(taxa)
        tree = random_tree(taxa, rng)
        nwk = write_newick(tree)
        for method in ("hop", "ola", "p2v"):
            v, bl, order = encode(nwk, method, taxa)
            assert is_valid(v, method, n)
            back = decode(v, method, taxa=order, branch_lengths=bl, as_tree=True)
            assert same_topology(back, nwk)
            # chaque clade garde sa longueur de branche
            def lens(root):
                out, under = {}, {}
                stack = [root]
                order_nodes = []
                while stack:
                    u = stack.pop()
                    order_nodes.append(u)
                    stack.extend(u.children)
                for u in reversed(order_nodes):
                    under[id(u)] = frozenset([u.name]) if u.is_leaf() else frozenset().union(*(under[id(c)] for c in u.children))
                    if u.parent is not None:
                        out[under[id(u)]] = u.length
                return out
            assert lens(back) == lens(parse_newick(nwk)), method


def test_vecteurs_invalides():
    assert validate([0, 2], "ola")          # a_2 = 2 n'est pas < 2
    assert validate([1, 0], "ola")          # a_1 doit valoir 0
    assert not validate([0, -1, 2], "ola")
    assert validate([0, 3], "p2v")          # v_1 <= 2
    assert validate([0, -1], "p2v")
    assert not validate([0, 2, 4], "p2v")
    assert not validate([1, 2, 1, 2], "hop")  # seul vecteur HOP pour n = 2
    assert validate([1, 1, 2, 2], "hop")    # 1re occurrence de 2 apres la 2e de 1
    assert validate([2, 1, 1, 2], "hop")    # doit commencer par 1
    assert validate([1, 1, 2], "hop")       # longueur impaire
    assert validate([0, 1.5], "ola")        # non entier
    assert validate([0, 1], "ola", n=4)     # mauvaise longueur pour n = 4
    try:
        decode([0, 5], "p2v")
        assert False
    except ValueError:
        pass


def test_erreurs_newick():
    for bad in ["(A,B,C);", "((A,B),C)", "((A,B),(A,C));", "(A,(B));"]:
        try:
            encode(bad, "ola")
            assert False, bad
        except ValueError:
            pass


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name)
    print("Tous les tests passent.")
