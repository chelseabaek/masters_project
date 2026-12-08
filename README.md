# Master's Project

This repository contains tools for representing phylogenetic trees and generating simulated DNA alignments for supervised learning experiments.

## Project structure

```text
encoding/
  tree_encodings.py       HOP, OLA, and Phylo2Vec conversion utilities
  test_tree_encodings.py  Encoding and Newick tests

simulation/
  generate_data.py        AliSim-backed dataset generator
  test_generate_data.py   Dataset generation tests
  data/                   Generated .npz datasets

test_data/
  arbre.nwk               Example Newick tree
```

### Main scripts

- `encoding/tree_encodings.py`: encodes Newick trees or files, decodes vectors, and optionally reroots unrooted trees.
- `encoding/test_tree_encodings.py`: tests encoding bijections, validation, branch lengths, polytomies, rerooting, and CLI behavior.
- `simulation/generate_data.py`: generates randomized trees and AliSim DNA alignments, then exports a NumPy `.npz` dataset.
- `simulation/test_generate_data.py`: tests rerooting, distributions, dataset contents, encoding, and AliSim generation when IQ-TREE is available.

## Requirements

- Python 3
- NumPy
- IQ-TREE 2 or 3 for dataset simulation

IQ-TREE must provide AliSim and be available as `iqtree2`, `iqtree3`, or `iqtree` in `PATH`. It can also be installed with Conda:

```bash
conda install -c bioconda iqtree
```

## Tree encodings

The [`encoding`](encoding) folder converts rooted phylogenetic trees in Newick format to and from:

- **HOP / LTSv** (`hop`)
- **OLA** (`ola`)
- **Phylo2Vec** (`p2v`)

The implementation preserves branch lengths and supports validation, unary nodes, polytomies, rerooting, and topology comparison.

### Python usage

Run from the repository root:

```python
import sys
sys.path.insert(0, "encoding")

from tree_encodings import encode, decode

newick = "((A:1,B:2):0.5,C:3);"
vector, branch_lengths, taxa = encode(newick, "ola")

decoded = decode(
    vector,
    "ola",
    taxa=taxa,
    branch_lengths=branch_lengths,
)

print(decoded)
```

### Command-line usage

Encode a Newick tree or file in all three formats:

```bash
python encoding/tree_encodings.py "((A,B),(C,D));"
python encoding/tree_encodings.py test_data/arbre.nwk
python encoding/tree_encodings.py test_data/arbre.nwk --method ola
```

Decode a vector:

```bash
python encoding/tree_encodings.py --decode hop "1 3 2 1 2 5 4 3 4 5"
python encoding/tree_encodings.py --decode ola "0 1 -1"
python encoding/tree_encodings.py --decode p2v "0 2 1"
```

For an unrooted tree, reroot it on the first taxon and optionally provide a taxon order:

```bash
python encoding/tree_encodings.py "((A,B),(C,D));" --reroot --taxa "A,B,C,D"
python encoding/tree_encodings.py --decode ola "0 1 -1" --taxa "A,B,C,D"
```

## Generate a simulation dataset

The [`simulation/generate_data.py`](simulation/generate_data.py) script generates random rooted trees, uses IQ-TREE AliSim to simulate DNA alignments, encodes the target trees, and saves everything to a compressed `.npz` file.

```bash
python simulation/generate_data.py \
  --n-taxa 8 \
  --n-samples 10000 \
  --length 1000 \
  --model JC \
  --topology yule \
  --branch-lengths exp:0.1 \
  --out simulation/data/train_n8.npz \
  --seed 1 \
  --workers 4
```

Supported topologies are `yule` and `uniform`. Branch-length distributions include exponential, uniform, lognormal, and fixed values. Use `--rooting taxon0` to reroot on the first taxon or `--rooting true` to retain the simulated tree root.

### Dataset contents

Each `.npz` file contains:

| Key | Shape | Description |
|---|---|---|
| `X` | `(N, n, L)` | Integer-coded DNA alignments |
| `y_hop` | `(N, 2n)` | HOP vectors |
| `y_ola` | `(N, n-1)` | OLA vectors |
| `y_p2v` | `(N, n-1)` | Phylo2Vec vectors |
| `bl_*` | `(N, 2n-1)` | Branch lengths |
| `newick` | `(N,)` | Target trees |
| `newick_sim` | `(N,)` | AliSim trees |
| `taxa` | `(n,)` | Taxon order |
| `metadata` | JSON | Generation parameters |

Load a dataset with:

```python
import sys
sys.path.insert(0, "simulation")
sys.path.insert(0, "encoding")

from generate_data import load_dataset, one_hot

data = load_dataset("simulation/data/train_n8.npz")
X = one_hot(data["X"], n_states=4)

print(data["X"].shape)
print(X.shape)
print(data["y_ola"].shape)
```

## Testing

Run the encoding tests:

```bash
python encoding/test_tree_encodings.py
python -m pytest encoding/test_tree_encodings.py
```

Run the simulation tests:

```bash
python simulation/test_generate_data.py
python -m pytest simulation/test_generate_data.py
```

AliSim-dependent tests are skipped when IQ-TREE is not installed.

## To use Google Colab's runtime
https://colab.research.google.com/drive/1bCq9FOStivtwlTgYNeAVC4mEJ8e_k5V1#scrollTo=KtawepeXM92n

## Development

Claude was used to assist with the implementation and testing of this project.
