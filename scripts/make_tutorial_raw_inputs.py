#!/usr/bin/env python
"""Build the raw inputs the data-preparation tutorial starts from.

    python scripts/make_tutorial_raw_inputs.py            # write them locally
    python scripts/make_tutorial_raw_inputs.py --push     # ... and upload

The first tutorial takes one Roman detector from the simulated image to
finished training pairs. The image and its truth index are small and public,
so the notebook downloads them from the OpenUniverse2024 bucket. The galaxy
catalogues and the spectrum library cover a whole healpix (15 GB), so this
script cuts out the part that one detector needs.

Everything keeps the file names, layout and column names of the originals.
The notebook therefore runs the package's own extraction code, unmodified, by
pointing ``ExtractionConfig(data_dir=...)`` at this directory:

``galaxy_<hp>.parquet``, ``galaxy_flux_<hp>.parquet``
    Redshifts and catalogue fluxes of every galaxy in the truth index.
``galaxy_sed_<hp>.hdf5``
    Spectra of the galaxies that a detection was matched to.
``grizli/CONF/``
    The grism configuration and sensitivity curve (Wang et al. 2022).
``released_rows.npz``
    The rows of the released dataset that came from this detector, for the
    notebook to compare its own result with, and every row of the example
    galaxy, which was observed in several visits.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from specsr_roman.extraction.batch import ExtractionConfig  # noqa: E402
from specsr_roman.extraction.catalog import detect_and_relabel, load_truth_index  # noqa: E402
from specsr_roman.extraction.download import sca_paths  # noqa: E402
from specsr_roman.extraction.frames import prepare_frames  # noqa: E402
from specsr_roman.grids import GRIZLI_PAD  # noqa: E402
from specsr_roman.paths import grizli_conf_dir  # noqa: E402

DEFAULT_REPO = "aryana-haghjoo/romansr-data"
HUB_DIR = "tutorial/raw_inputs"
#: The galaxy the notebook follows: H-alpha and [O III] both visible, z = 1.23.
EXAMPLE_ID = 10307100339698


def matched_ids(cfg: ExtractionConfig, img: str, truth) -> np.ndarray:
    """Object ids of the detections with a truth counterpart."""
    from grizli import model as gmodel

    with tempfile.TemporaryDirectory() as tmp:
        direct, grism = prepare_frames(img, tmp, cfg.grism_exptime)
        flt = gmodel.GrismFLT(grism_file=grism, direct_file=direct,
                              pad=GRIZLI_PAD, verbose=False)
        _, object_ids, _, matched = detect_and_relabel(flt, truth)
    return np.unique(object_ids[matched])


def build(cfg: ExtractionConfig, dataset: str, visit: int, sca: int, out: str) -> None:
    import h5py
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    os.makedirs(out, exist_ok=True)
    img, idx, _, _ = sca_paths(visit, sca, cfg.raw_dir)
    truth = load_truth_index(idx)
    in_frame = pa.array(np.unique(truth[0]))

    for src in (cfg.galaxy_parquet, cfg.flux_parquet):
        columns = ["galaxy_id", "ra", "dec", "redshift"] if src == cfg.galaxy_parquet else None
        table = pq.read_table(src, columns=columns)
        table = table.filter(pc.is_in(table["galaxy_id"], value_set=in_frame))
        pq.write_table(table, os.path.join(out, os.path.basename(src)), compression="zstd")

    ids = matched_ids(cfg, img, truth)
    dest = os.path.join(out, os.path.basename(cfg.sed_hdf5))
    with h5py.File(cfg.sed_hdf5, "r") as src, h5py.File(dest, "w") as new:
        new["meta/wave_list"] = src["meta/wave_list"][()]
        for gid in ids:
            key = f"galaxy/{gid // 100000}/{gid}"
            if key in src:
                new[key] = src[key][()]

    conf = os.path.join(out, "grizli", "CONF")
    os.makedirs(conf, exist_ok=True)
    for name in ("Roman.G150.conf", "sens_0720_2020.fits"):
        shutil.copyfile(grizli_conf_dir() / "CONF" / name, os.path.join(conf, name))

    with np.load(dataset, allow_pickle=True) as npz:
        data = {k: npz[k] for k in npz.files}
    n = len(data["ids"])
    here = (data["visit"] == visit) & (data["sca"] == sca)
    keep = np.where(here | (data["ids"] == EXAMPLE_ID))[0]
    rows = {k: v[keep] if v.ndim and v.shape[0] == n else v for k, v in data.items()}
    np.savez_compressed(os.path.join(out, "released_rows.npz"), **rows)

    print(f"{len(ids)} galaxy spectra, {int(here.sum())} released rows -> {out}")
    for root, _, files in os.walk(out):
        for f in sorted(files):
            p = os.path.join(root, f)
            print(f"  {os.path.relpath(p, out):36s} {os.path.getsize(p) / 1e6:6.2f} MB")


def push(out: str, repo_id: str) -> None:
    from huggingface_hub import HfApi

    HfApi().upload_folder(folder_path=out, path_in_repo=HUB_DIR,
                          repo_id=repo_id, repo_type="dataset")
    print(f"pushed -> https://huggingface.co/datasets/{repo_id}/tree/main/{HUB_DIR}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/ou2024")
    p.add_argument("--dataset", default="data/dataset/ou2024_h10307_dataset.npz")
    p.add_argument("--visit", type=int, default=16188)
    p.add_argument("--sca", type=int, default=10)
    p.add_argument("--out", default="data/tutorial_raw_inputs")
    p.add_argument("--push", action="store_true", help=f"upload to {DEFAULT_REPO}")
    p.add_argument("--repo-id", default=DEFAULT_REPO)
    args = p.parse_args()

    build(ExtractionConfig(data_dir=args.data_dir), args.dataset, args.visit, args.sca, args.out)
    if args.push:
        push(args.out, args.repo_id)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
