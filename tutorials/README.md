# Tutorials

Executable notebooks. Each one is committed **with its outputs**, so it can be
read straight through on GitHub or on the
[docs site](https://aryana-haghjoo.github.io/specsr-roman/) without running
anything — and the docs render exactly the run that was reviewed rather than
re-executing on every build.

| Notebook | What it covers |
|---|---|
| [`01_data_preparation.ipynb`](01_data_preparation.ipynb) | From the simulation to training pairs, on one real detector: get the data → match galaxies to their SEDs → turn SEDs into observed spectra → disperse to 2D → extract to 1D → select and split. A few minutes on a CPU, 4 GB of memory. |
| [`02_super_resolution.ipynb`](02_super_resolution.ipynb) | From a blurred spectrum to a sharp one: input → SR1 → P(z) → SR2, one stage at a time, then redshifts and line recovery on 512 test spectra and the limits of the output. ~2 min on a CPU. |

## Running them

```bash
pip install "specsr-roman[hub,extract]" jupyter   # [hub] is enough for the second
jupyter lab tutorials/
```

Neither needs the full dataset or a GPU. Every input is downloaded on first use.

**Data preparation** takes one H158 image and its truth index from the public
OpenUniverse2024 bucket (42 MB), and 15 MB of catalogues, SEDs and grism
configuration from the Hub. It writes to `tutorial_data/` next to the notebook.

**Super-resolution** takes a 512-row
[tutorial subset](https://huggingface.co/datasets/aryana-haghjoo/romansr-data/blob/main/tutorial/ou2024_h10307_tutorial.npz)
of the training data (3.8 MB) and the three published checkpoints (13 MB).

## The tutorial dataset

The subset is drawn from the **held-out side** of the canonical object-id
split, as a uniform random sample within it — no cherry-picking on brightness
or line strength. Both properties are load-bearing: the first makes every
number in the notebook an honest out-of-sample number, and the second keeps the
population's real mix of recoverable and undetectable lines, which is what the
recoverability-binned metric needs in order to mean anything.

Rebuild it from the full dataset with:

```bash
python scripts/make_tutorial_dataset.py            # writes it locally
python scripts/make_tutorial_dataset.py --push     # and uploads it
```

The row selection is a seeded permutation, so it reproduces exactly.

## The raw inputs of the data-preparation tutorial

The catalogues and SEDs of one healpix are 15 GB. The notebook needs one
detector, so `scripts/make_tutorial_raw_inputs.py` cuts out that part and keeps
the original file names and layout. The notebook can then run the package's own
extraction code on it. The cut also holds the released rows of that detector,
which the notebook checks its result against.

```bash
python scripts/make_tutorial_raw_inputs.py            # needs the full healpix files
python scripts/make_tutorial_raw_inputs.py --push
```

## Re-running a notebook before committing it

Outputs are part of the file, so refresh them deliberately:

```bash
jupyter nbconvert --to notebook --execute --inplace tutorials/02_super_resolution.ipynb
```

Check the diff before committing. Numbers that move are either a real change in
the chain or a change in what the notebook measures — both are worth a look,
and neither should arrive unnoticed inside a docs build.
