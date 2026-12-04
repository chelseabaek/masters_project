"""
tree_encodings.py
=================

Conversion entre arbres phylogenetiques (format Newick) et trois encodages
vectoriels, dans les deux sens, avec verification de validite.

  * HOP / LTSv   Chauve, Colijn & Zhang (2025), Phil. Trans. R. Soc. B 380:20230346.
                 Le vecteur s'appelle "LTSv representation" dans l'article, HOP est
                 l'operateur de rearrangement defini sur ces vecteurs.
                 Vecteur de longueur 2n, valeurs 1..n, chaque valeur apparait 2 fois.
  * OLA          Richman, Zhang & Matsen (2026), Bull. Math. Biol. 88:38.
                 Vecteur de longueur n-1, -i < a_i < i  (a_1 = 0).
  * Phylo2Vec    Penn et al. (2025), Syst. Biol. 74(2):250-261.
                 Vecteur de longueur n-1, 0 <= v_j <= 2j  (v_0 = 0).
                 Implementation alignee sur le code de reference des auteurs
                 (paquet phylo2vec 0.1.12).

Conventions communes
--------------------
  * Les encodages sont definis pour des arbres enracines binaires. Les arbres
    non binaires sont acceptes et rendus binaires avant l'encodage (voir
    make_binary) : noeuds a un seul enfant supprimes, polytomies resolues avec
    des branches de longueur 0 (decode(..., collapse_zero=True) les retrouve).
  * L'ordre des feuilles est fixe par la liste `taxa` : taxa[k] recoit l'indice k
    (0..n-1) pour OLA et Phylo2Vec, et l'etiquette k+1 (1..n) pour HOP, comme
    dans les articles. Sans `taxa`, les noms sont tries (les nombres dans
    l'ordre numerique).
  * Longueurs de branches : chaque encodage numerote les 2n-1 noeuds de l'arbre
    de facon canonique (indices 0..2n-2). Le vecteur `bl` de longueur 2n-1 donne
    la longueur de la branche au-dessus de chaque noeud (bl[racine] = longueur de
    la branche racine, 0 si absente). Les indices 0..n-1 sont toujours les
    feuilles dans l'ordre de `taxa`. Les indices n..2n-2 sont les noeuds
    internes :
        HOP        noeud interne d'etiquette i (2..n)  ->  n + i - 2
        OLA        noeud interne d'etiquette -k (1..n-1) ->  n + k - 1
        Phylo2Vec  noeud parent n..2n-2 de la matrice "ancestry" -> lui-meme

Utilisation rapide
------------------
    >>> from tree_encodings import encode, decode
    >>> v, bl, taxa = encode("((A:1,B:2):0.5,C:3);", "ola")
    >>> decode(v, "ola", taxa=taxa, branch_lengths=bl)
    '((A:1,B:2):0.5,C:3);'

En ligne de commande :
    python tree_encodings.py "((A,B),(C,D));"
    python tree_encodings.py arbres.nwk              (fichier, un ou plusieurs arbres)
    python tree_encodings.py arbres.nwk --reroot     (arbres non enracines)
    python tree_encodings.py --decode hop "1 3 2 1 2 5 4 3 4 5"
    python tree_encodings.py --decode ola vecteur.txt
"""

from __future__ import annotations

import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

METHODS = ("hop", "ola", "p2v")


# ---------------------------------------------------------------------------
# 1. Arbre et format Newick
# ---------------------------------------------------------------------------

class Node:
    """Noeud d'un arbre enracine. `id` sert a la numerotation canonique."""

    __slots__ = ("name", "length", "children", "parent", "id")

    def __init__(self, name: Optional[str] = None, length: Optional[float] = None):
        self.name = name
        self.length = length
        self.children: List["Node"] = []
        self.parent: Optional["Node"] = None
        self.id: Optional[int] = None

    def add_child(self, child: "Node") -> "Node":
        child.parent = self
        self.children.append(child)
        return child

    def is_leaf(self) -> bool:
        return not self.children

    def __repr__(self) -> str:
        return f"Node(name={self.name!r}, id={self.id}, n_children={len(self.children)})"


def postorder(root: Node) -> List[Node]:
    """Parcours postfixe (enfants avant parents), sans recursion."""
    out, stack = [], [(root, False)]
    while stack:
        node, seen = stack.pop()
        if seen:
            out.append(node)
        else:
            stack.append((node, True))
            for c in reversed(node.children):
                stack.append((c, False))
    return out


def leaves(root: Node) -> List[Node]:
    return [u for u in postorder(root) if u.is_leaf()]


_TOKEN = re.compile(r"\s*('(?:[^']|'')*'|\[[^\]]*\]|[(),:;]|[^\s(),:;\[\]']+)")


def parse_newick(newick: str) -> Node:
    """Lit une chaine Newick et renvoie la racine.

    Gere les noms (y compris entre apostrophes), les longueurs de branches,
    les etiquettes internes (ignorees ensuite) et les commentaires [...].
    """
    tokens = [t for t in _TOKEN.findall(newick.strip()) if not t.startswith("[")]
    if not tokens or tokens[-1] != ";":
        raise ValueError("La chaine Newick doit se terminer par ';'.")
    tokens = tokens[:-1]

    root = Node()
    current = root
    stack: List[Node] = []
    expect_length = False
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "(":
            stack.append(current)
            current = current.add_child(Node())
        elif tok == ",":
            if not stack:
                raise ValueError("Virgule hors parentheses dans le Newick.")
            current = stack[-1].add_child(Node())
        elif tok == ")":
            if not stack:
                raise ValueError("Parenthese fermante en trop dans le Newick.")
            current = stack.pop()
        elif tok == ":":
            expect_length = True
        else:
            if expect_length:
                try:
                    current.length = float(tok)
                except ValueError:
                    raise ValueError(f"Longueur de branche invalide : {tok!r}")
                expect_length = False
            else:
                name = tok
                if name.startswith("'"):
                    name = name[1:-1].replace("''", "'")
                current.name = name
        i += 1
    if stack:
        raise ValueError("Parentheses non fermees dans le Newick.")
    return root


def _fmt_len(x: float) -> str:
    return format(x, ".10g")


def _fmt_name(name: str) -> str:
    if re.search(r"[\s(),:;\[\]']", name):
        return "'" + name.replace("'", "''") + "'"
    return name


def write_newick(root: Node, lengths: bool = True) -> str:
    """Ecrit l'arbre en Newick (les noms internes ne sont pas ecrits)."""
    text: Dict[int, str] = {}
    for u in postorder(root):
        if u.is_leaf():
            s = _fmt_name(u.name if u.name is not None else "")
        else:
            s = "(" + ",".join(text[id(c)] for c in u.children) + ")"
        if lengths and u.length is not None:
            s += ":" + _fmt_len(u.length)
        text[id(u)] = s
    return text[id(root)] + ";"


def _natural_key(name: str):
    return [(0, int(t), "") if t.isdigit() else (1, 0, t) for t in re.split(r"(\d+)", name) if t]


def _check_binary_and_index(root: Node, taxa: Optional[Sequence[str]]) -> Tuple[List[str], Dict[int, int]]:
    """Verifie que l'arbre est binaire et associe chaque feuille a son indice 0..n-1.

    Renvoie (taxa, index) ou index[id(feuille)] = position dans taxa.
    """
    names = []
    for u in postorder(root):
        if u.is_leaf():
            if not u.name:
                raise ValueError("Toutes les feuilles doivent avoir un nom.")
            names.append(u.name)
        elif len(u.children) != 2:
            where = "a la racine" if u is root else "dans l'arbre"
            hint = (" (arbre non enracine ? enracinez-le d'abord, par exemple sur un groupe externe)"
                    if u is root and len(u.children) == 3 else "")
            raise ValueError(f"Noeud {where} avec {len(u.children)} enfants : "
                             f"l'arbre doit etre binaire{hint}.")
    if len(set(names)) != len(names):
        raise ValueError("Noms de feuilles en double.")
    if len(names) < 2:
        raise ValueError("Il faut au moins 2 feuilles.")
    if taxa is None:
        taxa = sorted(names, key=_natural_key)
    else:
        taxa = list(taxa)
        if sorted(taxa) != sorted(names):
            missing = set(names) - set(taxa)
            extra = set(taxa) - set(names)
            raise ValueError(f"`taxa` ne correspond pas aux feuilles (absents de taxa : "
                             f"{sorted(missing)}, en trop : {sorted(extra)}).")
    pos = {name: k for k, name in enumerate(taxa)}
    index = {id(u): pos[u.name] for u in postorder(root) if u.is_leaf()}
    return taxa, index


def _as_tree(tree) -> Node:
    # on travaille toujours sur une copie, pour ne pas modifier l'arbre de l'appelant
    return parse_newick(tree if isinstance(tree, str) else write_newick(tree))


def _add_lengths(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None and b is None:
        return None
    return (a or 0.0) + (b or 0.0)


def make_binary(root: Node, polytomies: str = "resolve",
                taxa: Optional[Sequence[str]] = None) -> Node:
    """Rend un arbre binaire (modifie l'arbre en place et renvoie la racine).

    * Noeuds a un seul enfant (ex. la racine de "(((3,1)4,(2,0)5)6);") :
      supprimes, leurs longueurs de branches sont additionnees. La topologie
      ne change pas.
    * Polytomies (noeud a k > 2 enfants) :
        polytomies="resolve" (defaut) : resolues de facon deterministe en
            peigne. Les enfants sont tries par plus petite feuille (selon
            l'ordre de `taxa`, sinon l'ordre alphabetique/numerique des noms)
            puis regroupes
            ((((c1,c2),c3),c4)...). Les nouvelles branches internes ont une
            longueur 0, ce qui permet de retrouver la polytomie au decodage
            avec decode(..., collapse_zero=True).
        polytomies="error" : leve une ValueError.
    """
    if polytomies not in ("resolve", "error"):
        raise ValueError("polytomies doit valoir 'resolve' ou 'error'.")

    # 1. Suppression des noeuds unaires
    for u in postorder(root):
        if len(u.children) == 1:
            child = u.children[0]
            child.length = _add_lengths(u.length, child.length)
            p = u.parent
            if p is None:
                child.parent = None
                root = child
            else:
                p.children[p.children.index(u)] = child
                child.parent = p

    # 2. Resolution des polytomies
    rank = {name: k for k, name in enumerate(taxa)} if taxa is not None else None
    min_name: Dict[int, object] = {}
    for u in postorder(root):
        if u.is_leaf():
            name = u.name or ""
            min_name[id(u)] = (rank.get(name, len(rank)), name) if rank is not None else _natural_key(name)
            continue
        min_name[id(u)] = min(min_name[id(c)] for c in u.children)
        if len(u.children) > 2:
            if polytomies == "error":
                hint = " (arbre non enracine ?)" if u is root and len(u.children) == 3 else ""
                raise ValueError(f"Noeud a {len(u.children)} enfants{hint} : l'arbre doit etre binaire.")
            kids = sorted(u.children, key=lambda c: min_name[id(c)])
            cur = kids[0]
            for c in kids[1:-1]:
                w = Node(length=0.0)
                w.add_child(cur)
                w.add_child(c)
                cur = w
            u.children = []
            u.add_child(cur)
            u.add_child(kids[-1])
    return root


def collapse_zero_branches(root: Node, tol: float = 0.0) -> Node:
    """Fusionne avec leur parent les noeuds internes dont la branche vaut <= tol
    (l'inverse de la resolution des polytomies). Modifie l'arbre en place."""
    for u in postorder(root):
        p = u.parent
        if p is not None and not u.is_leaf() and u.length is not None and u.length <= tol:
            idx = p.children.index(u)
            for c in u.children:
                c.parent = p
            p.children[idx:idx + 1] = u.children
    return root


def reroot_on_leaf(root: Node, leaf_name: str) -> Node:
    """Renvoie l'arbre non enracine correspondant, enracine sur la branche
    terminale de `leaf_name`.

    Sert a enraciner de facon fixe un arbre non enracine (racine a 3 enfants,
    comme dans les sorties d'IQ-TREE ou de RAxML) ou un arbre dont la racine
    n'a pas de sens (modeles reversibles comme JC ou GTR). La
    racine a pour enfants la feuille `leaf_name` (qui garde toute la longueur
    de sa branche) et le reste de l'arbre (branche de longueur 0). Les deux
    branches de l'ancienne racine sont fusionnees (longueurs additionnees).
    """
    # graphe non oriente : voisins[id] = liste de (noeud, longueur)
    nbrs: Dict[int, List] = {}
    nodes = postorder(root)
    for u in nodes:
        nbrs.setdefault(id(u), [])
    for u in nodes:
        for c in u.children:
            nbrs[id(u)].append((c, c.length or 0.0))
            nbrs[id(c)].append((u, c.length or 0.0))
    # suppression de l'ancienne racine (degre 2)
    if len(root.children) == 2:
        (a, la), (b, lb) = nbrs.pop(id(root))
        nbrs[id(a)] = [(x, l) for x, l in nbrs[id(a)] if x is not root] + [(b, la + lb)]
        nbrs[id(b)] = [(x, l) for x, l in nbrs[id(b)] if x is not root] + [(a, la + lb)]
    leaf = next((u for u in nodes if u.is_leaf() and u.name == leaf_name), None)
    if leaf is None:
        raise ValueError(f"Feuille {leaf_name!r} absente de l'arbre.")
    (start, pendant), = nbrs[id(leaf)]

    new_root = Node()
    new_root.add_child(Node(name=leaf.name, length=pendant))
    top = new_root.add_child(Node(name=start.name if start.is_leaf() else None, length=0.0))
    stack = [(start, leaf, top)]
    while stack:
        old, came_from, new = stack.pop()
        for nb, l in nbrs[id(old)]:
            if nb is came_from:
                continue
            child = new.add_child(Node(name=nb.name if not nbrs[id(nb)][1:] else None, length=l))
            stack.append((nb, old, child))
    return new_root


# ---------------------------------------------------------------------------
# 2. HOP / LTSv  (Chauve, Colijn & Zhang 2025)
# ---------------------------------------------------------------------------

def _hop_encode(root: Node, index: Dict[int, int], n: int) -> List[int]:
    # Etape 1 : min(u) = plus petite etiquette de feuille sous u (etiquettes 1..n)
    mn: Dict[int, int] = {}
    for u in postorder(root):
        mn[id(u)] = index[id(u)] + 1 if u.is_leaf() else min(mn[id(c)] for c in u.children)

    # Etape 2 : etiquette d'un noeud interne = max des min de ses deux enfants.
    # Une racine "plantee" (au-dessus de la vraie racine) porte l'etiquette 1.
    # Etape 3 : chemin P_i = du noeud etiquete i jusqu'a la feuille i ; on garde
    # les etiquettes des noeuds internes strictement entre les deux.
    def path_labels(start: Node, i: int) -> List[int]:
        out, u = [], start
        while not u.is_leaf():
            out.append(max(mn[id(c)] for c in u.children))
            u = next(c for c in u.children if mn[id(c)] == i)
        return out

    start_of = {}
    for u in postorder(root):
        if not u.is_leaf():
            lab = max(mn[id(c)] for c in u.children)
            start_of[lab] = next(c for c in u.children if mn[id(c)] == lab)

    # Etape 4 : v = (1) + v(P1) + (1) + v(P2) + (2) + ... + v(Pn) + (n)
    v = [1] + path_labels(root, 1) + [1]
    for i in range(2, n + 1):
        v += path_labels(start_of[i], i) + [i]
    return v


def validate_hop(v: Sequence[int], n: Optional[int] = None) -> List[str]:
    """Liste des raisons pour lesquelles `v` n'est pas un vecteur HOP valide
    (liste vide = valide). Definition 3.1 de Chauve et al. (2025)."""
    errors = []
    v = list(v)
    if any(not isinstance(x, int) or isinstance(x, bool) for x in v):
        try:
            if all(float(x).is_integer() for x in v):
                v = [int(x) for x in v]
            else:
                return ["Toutes les entrees doivent etre des entiers."]
        except (TypeError, ValueError):
            return ["Toutes les entrees doivent etre des entiers."]
    if len(v) % 2 or len(v) < 4:
        return [f"La longueur doit etre 2n avec n >= 2 (recue : {len(v)})."]
    if n is not None and len(v) != 2 * n:
        return [f"Pour n = {n} feuilles, la longueur doit etre {2 * n} (recue : {len(v)})."]
    n = len(v) // 2
    pos: Dict[int, List[int]] = {}
    for k, x in enumerate(v):
        pos.setdefault(x, []).append(k)
    bad = sorted(x for x in pos if not 1 <= x <= n)
    if bad:
        errors.append(f"Valeurs hors de 1..{n} : {bad}.")
    for i in range(1, n + 1):
        if len(pos.get(i, [])) != 2:
            errors.append(f"(i) La valeur {i} apparait {len(pos.get(i, []))} fois au lieu de 2.")
    if errors:
        return errors
    if v[0] != 1:
        errors.append("(ii) La premiere entree doit etre 1.")
    for i in range(2, n + 1):
        first_i, second_i = pos[i]
        second_prev = pos[i - 1][1]
        if not first_i < second_prev:
            errors.append(f"(iii) La 1re occurrence de {i} doit preceder la 2e occurrence de {i - 1}.")
        if not second_i > second_prev:
            errors.append(f"(iv) La 2e occurrence de {i} doit suivre la 2e occurrence de {i - 1}.")
    return errors


def _hop_decode(v: Sequence[int]) -> Node:
    """Algorithme de decodage de Chauve et al. : chaque paire de positions
    consecutives (v_j, v_j+1) donne une arete. Feuilles 1..n, noeuds internes
    n+1..2n (n+1 = racine plantee, retiree a la fin)."""
    n = len(v) // 2
    seen = set()
    occ = []  # 1 = premiere occurrence, 2 = deuxieme
    for x in v:
        occ.append(2 if x in seen else 1)
        seen.add(x)
    nodes = {k: Node() for k in range(1, 2 * n + 1)}
    for j in range(len(v) - 1):
        a, b = v[j], v[j + 1]
        oa, ob = occ[j], occ[j + 1]
        if (oa, ob) == (1, 1):
            parent, child = n + a, n + b
        elif (oa, ob) == (1, 2):
            parent, child = n + a, b
        elif (oa, ob) == (2, 2):
            parent, child = n + b, b
        else:  # (2, 1)
            parent, child = n + a + 1, n + b
        nodes[parent].add_child(nodes[child])
    planted = nodes[n + 1]
    root = planted.children[0]
    root.parent = None
    # identifiants canoniques
    for i in range(1, n + 1):
        nodes[i].id = i - 1
    for i in range(2, n + 1):
        nodes[n + i].id = n + i - 2
    return root


# ---------------------------------------------------------------------------
# 3. OLA  (Richman, Zhang & Matsen 2026)
# ---------------------------------------------------------------------------

def _ola_labels(root: Node, index: Dict[int, int]) -> Dict[int, int]:
    """Etiquettes canoniques (algorithme 1) : feuille = son indice 0..n-1,
    noeud interne = -max(clade-founder des deux enfants)."""
    cf: Dict[int, int] = {}
    lab: Dict[int, int] = {}
    for u in postorder(root):
        if u.is_leaf():
            cf[id(u)] = lab[id(u)] = index[id(u)]
        else:
            a, b = (cf[id(c)] for c in u.children)
            cf[id(u)] = min(a, b)
            lab[id(u)] = -max(a, b)
    return lab


def _ola_encode(root: Node, index: Dict[int, int], n: int) -> List[int]:
    lab = _ola_labels(root, index)
    parent = {id(c): u for u in postorder(root) for c in u.children}
    children = {id(u): list(u.children) for u in postorder(root)}
    leaf_of = {index[id(u)]: u for u in leaves(root)}
    a = [0] * (n - 1)
    # Algorithme 2 : on retire les feuilles de n-1 a 1 en notant l'etiquette de la soeur
    for i in range(n - 1, 0, -1):
        leaf = leaf_of[i]
        p = parent[id(leaf)]
        sister = next(c for c in children[id(p)] if c is not leaf)
        a[i - 1] = lab[id(sister)]
        gp = parent.get(id(p))
        if gp is not None:
            children[id(gp)] = [sister if c is p else c for c in children[id(gp)]]
            parent[id(sister)] = gp
        else:
            parent.pop(id(sister), None)
    return a


def validate_ola(a: Sequence[int], n: Optional[int] = None) -> List[str]:
    """Liste des raisons pour lesquelles `a` n'est pas un vecteur OLA valide
    (liste vide = valide). Condition : -i < a_i < i pour i = 1..n-1."""
    a = list(a)
    try:
        if not all(float(x).is_integer() for x in a):
            return ["Toutes les entrees doivent etre des entiers."]
    except (TypeError, ValueError):
        return ["Toutes les entrees doivent etre des entiers."]
    a = [int(x) for x in a]
    if len(a) < 1:
        return ["La longueur doit etre n-1 avec n >= 2."]
    if n is not None and len(a) != n - 1:
        return [f"Pour n = {n} feuilles, la longueur doit etre {n - 1} (recue : {len(a)})."]
    errors = []
    for i, x in enumerate(a, start=1):
        if not -i < x < i:
            errors.append(f"a_{i} = {x} hors de l'intervalle ]{-i}, {i}[ "
                          f"(valeurs permises : {-(i - 1)}..{i - 1}).")
    return errors


def _ola_decode(a: Sequence[int]) -> Node:
    """Algorithme 3 : on ajoute la feuille i en subdivisant la branche au-dessus
    du noeud d'etiquette a_i ; le nouveau noeud interne recoit l'etiquette -i."""
    n = len(a) + 1
    planted = Node()
    nodes: Dict[int, Node] = {0: planted.add_child(Node())}
    for i in range(1, n):
        target = nodes[a[i - 1]]
        p = target.parent
        w = Node()
        p.children[p.children.index(target)] = w
        w.parent = p
        w.add_child(target)
        nodes[-i] = w
        nodes[i] = w.add_child(Node())
    for k in range(n):
        nodes[k].id = k
    for k in range(1, n):
        nodes[-k].id = n + k - 1
    root = planted.children[0]
    root.parent = None
    return root


# ---------------------------------------------------------------------------
# 4. Phylo2Vec  (Penn et al. 2025)
# ---------------------------------------------------------------------------

def _p2v_encode(root: Node, index: Dict[int, int], n: int) -> List[int]:
    # "Cerises" : pour chaque noeud interne, [c1, c2, max(c1, c2)] ou c1, c2 sont
    # les plus petites feuilles des deux sous-arbres enfants.
    mn: Dict[int, int] = {}
    rows = {}
    for u in postorder(root):
        if u.is_leaf():
            mn[id(u)] = index[id(u)]
        else:
            c1, c2 = (mn[id(c)] for c in u.children)
            mn[id(u)] = min(c1, c2)
            rows[id(u)] = (c1, c2, max(c1, c2))
    # Ordre : on "cueille" a chaque etape la cerise disponible (enfants deja
    # cueillis ou feuilles) dont la plus grande feuille est maximale.
    done = set()
    ready = [u for u in postorder(root) if not u.is_leaf() and all(c.is_leaf() for c in u.children)]
    cherries = []
    while ready:
        u = max(ready, key=lambda x: rows[id(x)][2])
        ready.remove(u)
        cherries.append(rows[id(u)])
        done.add(id(u))
        p = u.parent
        if p is not None and all(c.is_leaf() or id(c) in done for c in p.children):
            ready.append(p)
    # Construction du vecteur (meme logique que _build_vector de la reference)
    v = [0] * (n - 1)
    for c1, c2, c_max in reversed(cherries):
        subset = [r for r in cherries if r[2] <= c_max]
        idx = next(k for k, r in enumerate(subset) if c_max in r[:2])
        v[c_max - 1] = min(c1, c2) if idx == 0 else c_max - 1 + idx
    return v


def validate_p2v(v: Sequence[int], n: Optional[int] = None) -> List[str]:
    """Liste des raisons pour lesquelles `v` n'est pas un vecteur Phylo2Vec valide
    (liste vide = valide). Condition : 0 <= v_j <= 2j pour j = 0..n-2."""
    v = list(v)
    try:
        if not all(float(x).is_integer() for x in v):
            return ["Toutes les entrees doivent etre des entiers."]
    except (TypeError, ValueError):
        return ["Toutes les entrees doivent etre des entiers."]
    v = [int(x) for x in v]
    if len(v) < 1:
        return ["La longueur doit etre n-1 avec n >= 2."]
    if n is not None and len(v) != n - 1:
        return [f"Pour n = {n} feuilles, la longueur doit etre {n - 1} (recue : {len(v)})."]
    return [f"v[{j}] = {x} hors de l'intervalle 0..{2 * j}." for j, x in enumerate(v) if not 0 <= x <= 2 * j]


def _p2v_pairs(v: Sequence[int]) -> List[Tuple[int, int]]:
    pairs: List[Tuple[int, int]] = []
    for i in range(len(v) - 1, -1, -1):
        if v[i] <= i:
            pairs.append((v[i], i + 1))
    for j in range(1, len(v)):
        nxt = j + 1
        if v[j] == 2 * j:
            pairs.append((0, nxt))
        elif v[j] > j:
            k = v[j] - 2 * j  # indice negatif, comme dans la reference
            pairs.insert(k, (pairs[k - 1][0], nxt))
    return pairs


def _p2v_decode(v: Sequence[int]) -> Node:
    n = len(v) + 1
    nodes = {k: Node() for k in range(2 * n - 1)}
    top = {}  # feuille -> plus haut noeud deja construit qui la contient
    nxt = n
    for c1, c2 in _p2v_pairs(v):
        a, b = top.get(c1, c1), top.get(c2, c2)
        nodes[nxt].add_child(nodes[a])
        nodes[nxt].add_child(nodes[b])
        top[c1] = top[c2] = nxt
        nxt += 1
    for k, node in nodes.items():
        node.id = k
    return nodes[2 * n - 2]


# ---------------------------------------------------------------------------
# 5. Interface generale
# ---------------------------------------------------------------------------

_ENC = {"hop": _hop_encode, "ola": _ola_encode, "p2v": _p2v_encode}
_DEC = {"hop": _hop_decode, "ola": _ola_decode, "p2v": _p2v_decode}
_VAL = {"hop": validate_hop, "ola": validate_ola, "p2v": validate_p2v}


def _method(method: str) -> str:
    m = method.lower().replace("phylo2vec", "p2v").replace("ltsv", "hop")
    if m not in METHODS:
        raise ValueError(f"Methode inconnue {method!r} (choix : hop, ola, p2v).")
    return m


def n_leaves_from_vector(v: Sequence[int], method: str) -> int:
    return len(v) // 2 if _method(method) == "hop" else len(v) + 1


def validate(v: Sequence[int], method: str, n: Optional[int] = None) -> List[str]:
    """Liste des erreurs (vide si le vecteur est valide)."""
    return _VAL[_method(method)](v, n)


def is_valid(v: Sequence[int], method: str, n: Optional[int] = None) -> bool:
    """True si `v` est un vecteur valide pour l'encodage `method`
    ('hop', 'ola' ou 'p2v'), donc decodable en un arbre."""
    return not validate(v, method, n)


def _clade_masks(root: Node, index: Dict[int, int]) -> Dict[int, int]:
    """Masque binaire des feuilles sous chaque noeud (pour apparier les noeuds)."""
    m: Dict[int, int] = {}
    for u in postorder(root):
        m[id(u)] = (1 << index[id(u)]) if u.is_leaf() else (m[id(u.children[0])] | m[id(u.children[1])])
    return m


def encode(tree, method: str, taxa: Optional[Sequence[str]] = None,
           polytomies: str = "resolve", reroot: bool = False
           ) -> Tuple[List[int], List[float], List[str]]:
    """Encode un arbre (chaine Newick ou Node).

    L'arbre est d'abord rendu binaire (voir make_binary) : les noeuds a un seul
    enfant sont supprimes et, si polytomies="resolve", les polytomies sont
    resolues avec des branches de longueur 0. Avec polytomies="error", un
    arbre non binaire leve une ValueError.

    Avec reroot=True, l'arbre est d'abord considere comme non enracine puis
    enracine sur la branche du premier taxon de `taxa` (voir reroot_on_leaf).
    A utiliser pour les arbres non enracines (racine a 3 enfants).

    Renvoie (vecteur, longueurs_de_branches, taxa) :
      * vecteur : liste d'entiers selon `method` ('hop', 'ola', 'p2v') ;
      * longueurs_de_branches : liste de 2n-1 reels (0.0 si absente du Newick),
        indexee par la numerotation canonique decrite en tete de fichier ;
      * taxa : l'ordre des feuilles utilise (a conserver pour decoder).
    """
    m = _method(method)
    root = make_binary(_as_tree(tree), polytomies, taxa)
    if reroot:
        first = taxa[0] if taxa is not None else min(
            (u.name or "" for u in leaves(root)), key=_natural_key)
        root = reroot_on_leaf(root, first)
    taxa, index = _check_binary_and_index(root, taxa)
    n = len(taxa)
    v = _ENC[m](root, index, n)

    # Longueurs : on decode v pour obtenir la numerotation canonique, puis on
    # apparie chaque noeud canonique au noeud d'origine qui a le meme clade.
    length_of = {}
    masks = _clade_masks(root, index)
    for u in postorder(root):
        length_of[masks[id(u)]] = u.length if u.length is not None else 0.0
    canon = _DEC[m](v)
    cidx = {id(u): u.id for u in leaves(canon)}
    cmasks = _clade_masks(canon, cidx)
    bl = [0.0] * (2 * n - 1)
    for u in postorder(canon):
        bl[u.id] = length_of[cmasks[id(u)]]
    return v, bl, taxa


def decode(v: Sequence[int], method: str, taxa: Optional[Sequence[str]] = None,
           branch_lengths: Optional[Sequence[float]] = None, as_tree: bool = False,
           collapse_zero: bool = False):
    """Decode un vecteur en arbre.

    Avec branch_lengths et collapse_zero=True, les branches internes de
    longueur 0 sont fusionnees, ce qui redonne les polytomies resolues par
    encode().

    Renvoie une chaine Newick (ou un Node si as_tree=True). Sans `taxa`, les
    feuilles sont nommees par leur indice (0..n-1 pour OLA et Phylo2Vec,
    1..n pour HOP, comme dans les articles). Leve ValueError si `v` est invalide.
    """
    m = _method(method)
    v = [int(x) for x in v]
    errors = _VAL[m](v)
    if errors:
        raise ValueError(f"Vecteur {m.upper()} invalide :\n  - " + "\n  - ".join(errors))
    n = n_leaves_from_vector(v, m)
    if taxa is not None and len(taxa) != n:
        raise ValueError(f"`taxa` contient {len(taxa)} noms mais le vecteur code {n} feuilles.")
    if branch_lengths is not None and len(branch_lengths) != 2 * n - 1:
        raise ValueError(f"`branch_lengths` doit avoir {2 * n - 1} valeurs (recu : {len(branch_lengths)}).")
    root = _DEC[m](v)
    for u in postorder(root):
        if u.is_leaf():
            u.name = taxa[u.id] if taxa is not None else str(u.id + 1 if m == "hop" else u.id)
        if branch_lengths is not None:
            u.length = float(branch_lengths[u.id])
    if branch_lengths is not None and root.length == 0.0:
        root.length = None
    if collapse_zero:
        if branch_lengths is None:
            raise ValueError("collapse_zero=True demande des branch_lengths.")
        root = collapse_zero_branches(root)
    return root if as_tree else write_newick(root)


# Raccourcis explicites
def newick_to_hop(newick, taxa=None):
    return encode(newick, "hop", taxa)


def newick_to_ola(newick, taxa=None):
    return encode(newick, "ola", taxa)


def newick_to_p2v(newick, taxa=None):
    return encode(newick, "p2v", taxa)


def hop_to_newick(v, taxa=None, branch_lengths=None):
    return decode(v, "hop", taxa, branch_lengths)


def ola_to_newick(v, taxa=None, branch_lengths=None):
    return decode(v, "ola", taxa, branch_lengths)


def p2v_to_newick(v, taxa=None, branch_lengths=None):
    return decode(v, "p2v", taxa, branch_lengths)


def is_valid_hop(v, n=None) -> bool:
    return not validate_hop(v, n)


def is_valid_ola(v, n=None) -> bool:
    return not validate_ola(v, n)


def is_valid_p2v(v, n=None) -> bool:
    return not validate_p2v(v, n)


# ---------------------------------------------------------------------------
# 6. Outils de comparaison
# ---------------------------------------------------------------------------

def clades(tree) -> set:
    """Ensemble des clades (frozensets de noms de feuilles) d'un arbre enracine."""
    root = _as_tree(tree)
    under: Dict[int, frozenset] = {}
    for u in postorder(root):
        under[id(u)] = (frozenset([u.name]) if u.is_leaf()
                        else frozenset().union(*(under[id(c)] for c in u.children)))
    return set(under.values())


def same_topology(t1, t2) -> bool:
    """True si deux arbres enracines ont la meme topologie (memes clades)."""
    return clades(t1) == clades(t2)


# ---------------------------------------------------------------------------
# 7. Ligne de commande
# ---------------------------------------------------------------------------

def _read_input(arg: str) -> str:
    """Texte direct, chemin d'un fichier, ou '-' pour l'entree standard.
    (Sous Windows, une ligne de commande est limitee a ~32 000 caracteres :
    pour les grands arbres, passer par un fichier.)"""
    if arg == "-":
        return sys.stdin.read()
    if os.path.isfile(arg):
        with open(arg, encoding="utf-8") as f:
            return f.read()
    return arg


def _main(argv: List[str]) -> int:
    import argparse
    p = argparse.ArgumentParser(
        description="Encode un ou plusieurs arbres Newick en HOP, OLA et Phylo2Vec, "
                    "ou decode un vecteur (--decode).")
    p.add_argument("entree", help="arbre Newick, fichier contenant un ou plusieurs arbres, "
                                  "ou '-' pour l'entree standard ; avec --decode : le vecteur "
                                  "(ou un fichier qui le contient)")
    p.add_argument("--decode", metavar="METHODE", choices=list(METHODS),
                   help="decoder un vecteur hop, ola ou p2v au lieu d'encoder un arbre")
    p.add_argument("--reroot", action="store_true",
                   help="enraciner sur le premier taxon (pour les arbres non enracines)")
    p.add_argument("--taxa", help="fichier contenant l'ordre des taxons (un nom par ligne, "
                                  "ou separes par des virgules)")
    p.add_argument("--method", choices=list(METHODS), help="n'afficher qu'un encodage")
    a = p.parse_args(argv)

    taxa = None
    if a.taxa:
        taxa = [x for x in re.split(r"[\s,]+", _read_input(a.taxa)) if x]

    text = _read_input(a.entree)
    if a.decode:
        v = [int(x) for x in re.split(r"[\s,]+", text.strip().strip("[]()")) if x]
        errors = validate(v, a.decode)
        if errors:
            print("Vecteur invalide :")
            for e in errors:
                print("  -", e)
            return 1
        print(decode(v, a.decode, taxa=taxa))
        return 0

    trees = [s.strip() + ";" for s in text.split(";") if s.strip()]
    if not trees:
        p.error("aucun arbre trouve dans l'entree.")
    labels = {"hop": "HOP      ", "ola": "OLA      ", "p2v": "Phylo2Vec"}
    for k, nwk in enumerate(trees):
        if len(trees) > 1:
            print(f"# Arbre {k + 1}")
        order = None
        for m in ([a.method] if a.method else ["hop", "ola", "p2v"]):
            v, _, order = encode(nwk, m, taxa if order is None else order, reroot=a.reroot)
            if m == (a.method or "hop"):
                print("Ordre des feuilles :", order)
            print(f"{labels[m]} :", v)
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))