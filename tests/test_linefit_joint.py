"""Shared-width joint fits: the flux of a blend goes to the right line."""

import numpy as np

from specsr_roman.evaluation.band_figures import flux_stats
from specsr_roman.evaluation.linefit import (
    HBETA_OIII_REST_UM,
    NII_HALPHA_REST_UM,
    fit_hbeta_oiii,
    fit_nii_halpha,
)

C = 299792.458


def _spectrum(z, rest, amps, sigma_kms, wl=None):
    wl = np.linspace(1.0, 1.93, 4000) if wl is None else wl
    y = 0.2 + 0.05 * (wl - 1.4)
    for r, a in zip(rest, amps, strict=True):
        c = r * (1 + z)
        y = y + a * np.exp(-0.5 * ((wl - c) / (sigma_kms / C * c)) ** 2)
    return wl, y


def test_hbeta_oiii_recovers_doublet_ratio():
    wl, y = _spectrum(2.0, HBETA_OIII_REST_UM, (0.4, 1 / 2.98, 1.0), 400.0)
    fit = fit_hbeta_oiii(wl, y, 2.0)
    a = np.asarray(fit["amp"])
    assert abs(a[2] / a[1] - 2.98) < 0.05
    assert abs(fit["sigma_kms"] - 400.0) < 5


def test_hbeta_off_grid_is_dropped_only_when_allowed():
    z = 1.03                                  # H-beta at 0.987 um, below the band
    wl, y = _spectrum(z, HBETA_OIII_REST_UM[1:], (1 / 2.98, 1.0), 400.0)
    assert fit_hbeta_oiii(wl, y, z) is None
    fit = fit_hbeta_oiii(wl, y, z, require_all=False)
    assert np.isnan(fit["amp"][0])
    assert abs(fit["amp"][2] - 1.0) < 0.02


def test_nii_halpha_ratio():
    wl, y = _spectrum(1.2, NII_HALPHA_REST_UM, (0.1 / 2.94, 1.0, 0.1), 120.0)
    a = fit_nii_halpha(wl, y, 1.2)["amp"]
    assert abs((a[0] + a[2]) / a[1] - (0.1 / 2.94 + 0.1)) < 0.01


def test_flux_stats_log_offset_ignores_nonpositive():
    ref = np.ones(4)
    st = flux_stats(np.array([0.5, 2.0, 2.0, -1.0]), ref)
    assert st["median_log_offset"] == np.log10(2.0)
    assert st["nonpositive_frac"] == 0.25


def test_roman_cache_filenames(tmp_path):
    from specsr_roman.evaluation.band_figures import BANDS, load_band_caches

    roman = BANDS[0]
    for value, name in enumerate(("pred_cache.npz", "pred_cache_roman3.npz")):
        np.savez(tmp_path / name, ab_h158=[value])
        cache = load_band_caches([roman], str(tmp_path))[roman]
        assert cache["ab_h158"][0] == value
