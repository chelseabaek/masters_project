from generate_data import load_dataset, one_hot
from tree_encodings import decode

d = load_dataset("data/train_n8.npz")

print(d.keys())            # everything the file contains
print(d["metadata"])       # parameters used to generate it
print(d["taxa"])           # taxon order: ['T0', 'T1', ..., 'T7']
print(d["X"].shape)        # (10000, 8, 1000): examples, taxa, sites
print(d["y_ola"].shape)    # (10000, 7)