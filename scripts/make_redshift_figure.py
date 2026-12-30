"""Build the combined redshift figure from the frozen reserved-test predictions."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter

KEYS = ("roman3", "rubin_y1", "rubin_y10", "photonly")
# Same configuration labels as the line-flux and S/N figures.
TITLES = ("Roman Y106, J129, H158", r"+ Rubin $ugrizy$, 1 yr",
          r"+ Rubin $ugrizy$, 10 yr", "9 bands, no spectrum")
COLORS = [plt.cm.plasma(t) for t in (0.52, 0.72, 0.18)] + ["0.5"]
MARKERS = "osD^"  # Same order and symbols as the line-response figure.


def load_predictions(cache_dir):
    predictions = []
    for key in KEYS:
        path = cache_dir / f"pred_cache_{key}.npz"
        if key == "roman3" and not path.exists():
            path = cache_dir / "pred_cache.npz"
        with np.load(path) as data:
            fields = ("dataset_row", "object_id", "z_true", "line_snr")
            if not predictions:
                reference = {k: data[k] for k in fields}
            else:
                for k in fields:
                    np.testing.assert_array_equal(data[k], reference[k], err_msg=f"{key}: {k}")
            predictions.append(data["z_pred"])
    bins = np.digitize(reference["line_snr"].max(axis=1), [2, 3, 6])
    return reference["z_true"], np.stack(predictions), reference["object_id"], bins


def nmad(errors):
    centered = errors - np.median(errors, axis=1, keepdims=True)
    return 1.4826 * np.median(abs(centered), axis=1)


def statistics(errors, bins, rows):
    scatter = np.stack([nmad(errors[:, rows[bins[rows] == i]]) for i in range(4)], axis=1)
    # The control and the 10-year grism model use identical imaging depths.
    return np.vstack([scatter, scatter[3] / scatter[2]])


def bootstrap(errors, ids, bins, draws=3000):
    rng = np.random.default_rng(42)
    _, groups = np.unique(ids, return_inverse=True)
    visits = np.split(np.argsort(groups), np.cumsum(np.bincount(groups))[:-1])
    samples = []
    for _ in range(draws):
        selection = rng.integers(len(visits), size=len(visits))
        rows = np.concatenate([visits[i] for i in selection])
        samples.append(statistics(errors, bins, rows))
    return np.percentile(samples, [2.5, 97.5], axis=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("redshift.pdf"))
    args = parser.parse_args()
    truth, predictions, ids, bins = load_predictions(args.cache_dir)
    errors = (predictions - truth) / (1 + truth)
    values = statistics(errors, bins, np.arange(len(ids)))
    low, high = bootstrap(errors, ids, bins)
    counts = np.bincount(bins)
    for i, n in enumerate(counts):
        print(f"n={n}, gain={values[4,i]:.2f} [{low[4,i]:.2f}, {high[4,i]:.2f}]")

    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix",
                         "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.15, 5.75))
    grid = fig.add_gridspec(3, 4, left=.106, right=.935, bottom=.135, top=.95,
                            height_ratios=[1, 1.03, .65], wspace=.12, hspace=.44)
    top = grid[0, :].subgridspec(1, 5, width_ratios=[1, 1, 1, 1, .06], wspace=.12)
    density = []
    for i, predicted in enumerate(predictions):
        ax = fig.add_subplot(top[0, i])
        out = abs(errors[i]) > .15
        density.append(ax.hexbin(truth, predicted, gridsize=30, mincnt=1, cmap="viridis",
                                 extent=(.4, 2.7, .4, 2.7), linewidths=.2))
        ax.plot([.4, 2.7], [.4, 2.7], "--", lw=.7, color="0.4")
        # Circle the cells that hold outliers, centered on the drawn hexagons.
        cells = density[-1].get_offsets()
        points = np.column_stack([truth[out], predicted[out]])
        near = np.argmin(((points[:, None] - cells) ** 2).sum(axis=2), axis=1)
        ax.scatter(*cells[np.unique(near)].T, s=20, facecolors="none",
                   edgecolors="0.1", linewidths=.6)
        ax.set(xlim=(.4, 2.7), ylim=(.4, 2.7), xticks=[.5, 1, 1.5, 2, 2.5],
               yticks=[.5, 1, 1.5, 2, 2.5], xlabel="True redshift")
        ax.tick_params(labelleft=i == 0, length=2.5, pad=2)
        if not i:
            ax.set_ylabel("Predicted redshift")
        ax.set_title(TITLES[i], fontsize=7.5)
        ax.text(.05, .94, rf"$\sigma_{{\rm NMAD}}={nmad(errors)[i]:.4f}$"
                + f"\nOutliers: {out.sum()}", transform=ax.transAxes, va="top", fontsize=6.5,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6",
                          lw=.6, alpha=.9))
    # One color scale for all four panels, so the colorbar applies to each.
    norm = LogNorm(1, max(h.get_array().max() for h in density))
    for h in density:
        h.set_norm(norm)
    bar = fig.colorbar(density[-1], cax=fig.add_subplot(top[0, 4]))
    bar.set_label("Count", fontsize=7)
    bar.ax.tick_params(labelsize=7, pad=2)

    scatter = fig.add_subplot(grid[1, :])
    gain = fig.add_subplot(grid[2, :], sharex=scatter)
    for ax in (scatter, gain):
        ax.axvspan(-.5, .5, color="#e9eff5", zorder=0)
        ax.set_xlim(-.5, 3.5)
        ax.grid(axis="y", color="0.88", lw=.5)
        ax.tick_params(length=3)
    for i in range(5):
        ax = scatter if i < 4 else gain
        offset = (i - 1.5) * .075 if i < 4 else 0
        ax.errorbar(np.arange(4) + offset, values[i],
                    yerr=[values[i] - low[i], high[i] - values[i]],
                    color=COLORS[i] if i < 4 else "#185573", capsize=2.5,
                    marker=MARKERS[i] if i < 4 else "o", ms=4, lw=1,
                    label=TITLES[i] if i < 4 else None)
    scatter.set_yscale("log")
    scatter.set_ylim(.83e-3, .016)
    scatter.set_yticks([.001, .002, .005, .01], ["0.001", "0.002", "0.005", "0.010"])
    scatter.yaxis.set_minor_formatter(NullFormatter())
    scatter.tick_params(labelbottom=False)
    scatter.set_ylabel(r"$\sigma_{\rm NMAD}$", fontsize=10)
    scatter.legend(loc="upper center", bbox_to_anchor=(.5, .64), ncol=4,
                   fontsize=7, handlelength=1.4, columnspacing=1.2, frameon=False)
    gain.set_ylabel("Precision gain")
    gain.set_yticks([6, 8, 10, 12, 14], [f"{i}×" for i in (6, 8, 10, 12, 14)])
    labels = [r"$<2$", r"$2\leq\mathrm{S/N}<3$", r"$3\leq\mathrm{S/N}<6$", r"$\geq 6$"]
    gain.set_xticks(range(4), [f"{label}\n$n={n}$" for label, n in
                               zip(labels, counts, strict=True)])
    gain.set_xlabel("Highest expected line S/N")
    # Keep the aligned panels close while leaving room for the top-row labels.
    pos = gain.get_position()
    gain.set_position([pos.x0, pos.y0, pos.width, scatter.get_position().y0 - pos.y0 - .022])
    metadata = {"CreationDate": None} if args.output.suffix.lower() == ".pdf" else None
    fig.savefig(args.output, dpi=300, metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    main()
