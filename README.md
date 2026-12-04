# Encoding

This folder contains utilities for converting rooted phylogenetic trees in Newick format to and from three vector encodings:

- **HOP / LTSv** (`hop`)
- **OLA** (`ola`)
- **Phylo2Vec** (`p2v`)

The implementation is in [`tree_encodings.py`](encoding/tree_encodings.py), and [`test_tree_encodings.py`](encoding/test_tree_encodings.py) contains exhaustive and randomized tests.

## Features

- Encode Newick trees as integer vectors.
- Decode vectors back to Newick trees.
- Preserve branch lengths during encoding and decoding.
- Validate whether a vector is a valid representation.
- Handle unary nodes and polytomies.
- Convert between trees and vectors with a Python API or command line.

## Python usage

Run from this folder:

```bash
python
```

```python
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

To compare the same tree in all three encodings:

```python
from tree_encodings import encode

newick = "((A,B),(C,D));"
v_hop, _, taxa = encode(newick, "hop")
v_ola = encode(newick, "ola", taxa)[0]
v_p2v = encode(newick, "p2v", taxa)[0]

print(v_hop)
print(v_ola)
print(v_p2v)
```

## Command-line usage

Encode a Newick tree in all three formats:

```bash
python tree_encodings.py "((A,B),(C,D));"
```

Decode a vector:

```bash
python tree_encodings.py --decode hop "1 3 2 1 2 5 4 3 4 5"
python tree_encodings.py --decode ola "0 1 -1"
python tree_encodings.py --decode p2v "0 2 1"
```

## Testing

The tests run without additional command-line dependencies:

```bash
python test_tree_encodings.py
```

They can also be run with pytest:

```bash
python -m pytest test_tree_encodings.py
```

## Simulating sequences with AliSim

AliSim, included with IQ-TREE 2.4.0 or later, simulates sequence alignments
from a Newick tree. The example tree is in `simulation/example_tree.nwk`.
With IQ-TREE 3 installed, run this from the repository root:

```bash
iqtree3 --alisim simulation/alignment \
  -m "HKY{2.0}+F{0.25/0.25/0.25/0.25}+G4{0.5}" \
  -t simulation/example_tree.nwk \
  --length 1000 \
  --out-format fasta \
  -seed 12345
```

This simulates a 1,000-site DNA alignment under HKY (transition/transversion
ratio 2, equal base frequencies) with four-category gamma-distributed rate
variation (shape 0.5), and writes `simulation/alignment.fa`. The fixed seed
makes the simulation reproducible. For IQ-TREE 2 installations, replace
`iqtree3` with `iqtree2`.

## Development

Claude was used to assist with the implementation and testing of this folder.
