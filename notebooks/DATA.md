# Provenance of `bace.csv`

`bace.csv` is third-party data redistributed here only so that the
walkthrough notebooks run without a network connection. It is **not**
covered by the MIT licence in [`LICENSE`](../LICENSE), which applies to
the FRAME source code. This file records where the data came from, what
was changed, and how to cite it.

## Origin

| | |
|---|---|
| Downloaded from | `https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv` |
| Via | The `BACE_URL` constant in DeepChem's MoleculeNet loader, [`deepchem/molnet/load_function/bace_datasets.py`](https://github.com/deepchem/deepchem/blob/455d07f3e17e880a4d980b5b0365e4a02b417e14/deepchem/molnet/load_function/bace_datasets.py) |
| Retrieved | November 2026 |
| Upstream file | 1513 rows, 595 columns |
| File here | 1513 rows, 5 columns |


The underlying measurements are published IC50 values for inhibitors of
human beta-secretase 1 (BACE-1), compiled by Subramanian *et al.* and
later included in the MoleculeNet benchmark collection.

## What was changed

Four columns are taken verbatim from the upstream file and renamed to
the column names FRAME expects. Every value in them is unchanged:

| Column here | Upstream column | Content |
|---|---|---|
| `id` | `CID` | Compound identifier (`BACE_1`, `BACE_2`, …) |
| `smiles` | `mol` | SMILES string |
| `class` | `Class` | Binary activity label |
| `label` | `pIC50` | Continuous potency value |

The remaining 590 upstream columns are precomputed molecular
descriptors. None of them are redistributed here.

The `set` column is **not** from the upstream file and is original to
this repository. Upstream ships a `Model` column holding the split used
in the original publication (Train 203 / Valid 45 / Test 1265). That
column was dropped. `set` was generated instead with this repository's
own `frame_scaffold` command, which groups molecules by Bemis–Murcko
scaffold and assigns each whole group to one subset, giving train 1210 /
valid 151 / test 152 across 671 scaffolds, with no scaffold appearing in
more than one subset.

## How to cite

Cite the primary publication, which is the source of the measurements:

> Subramanian, G.; Ramsundar, B.; Pande, V.; Denny, R. A. Computational
> Modeling of β-Secretase 1 (BACE-1) Inhibitors Using Ligand Based
> Approaches. *J. Chem. Inf. Model.* **2016**, *56* (10), 1936–1949.
> https://doi.org/10.1021/acs.jcim.6b00290

Cite the benchmark collection the file was obtained from:

> Wu, Z.; Ramsundar, B.; Feinberg, E. N.; Gomes, J.; Geniesse, C.;
> Pappu, A. S.; Leswing, K.; Pande, V. MoleculeNet: A Benchmark for
> Molecular Machine Learning. *Chem. Sci.* **2018**, *9*, 513–530.
> https://doi.org/10.1039/C7SC02664A

The DeepChem library, whose loader supplied the download URL, is
distributed under the MIT Licence (Copyright 2017 PandeLab) and asks to
be cited as:

> Ramsundar, B.; Eastman, P.; Walters, P.; Pande, V.; Leswing, K.; Wu,
> Z. *Deep Learning for the Life Sciences*; O'Reilly Media, 2019.

## Licence status

As of the retrieval date above, no licence or terms of use is published
for the dataset files hosted in the `deepchemdata` bucket. DeepChem's
MIT licence covers the code in its repository; this CSV is not part of
that repository. DeepChem's own licensing documentation addresses the
library and commercial use of it, and says nothing about the datasets
its loaders download.

The columns kept here are factual measurements and structures drawn from
the published literature rather than creative expression. Note that in
the EU, database rights can apply to a compilation independently of
copyright in its contents.

If you need a definitive position for a publication or for any
commercial use, confirm it with the rights holders or with your
institution's legal or research-support services. Nothing in this file
is legal advice.

## Reproducing this file without redistributing the data

`frame_scaffold` regenerates the `set` column, so the file can be
rebuilt from the upstream download:

```bash
curl -O https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv
```

Then keep `CID`, `mol`, `Class` and `pIC50`, rename them to `id`,
`smiles`, `class` and `label`, and run `frame_scaffold` on the result.
