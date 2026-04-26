"""Time-series feature representations used in the §3.1 feature study.

The thesis compares three static representations of a dynamic response:

- ``envelope`` (length-1 per channel) - mean of the Hilbert envelope.
- ``rms_kurt`` (length-2 per channel) - RMS + excess kurtosis.
- ``rms_kurt_sc`` (length-3 per channel) - RMS + excess kurtosis + spectral centroid.

Each representation is computed independently for the five response channels
``[x, v, kx, cv, a]``. Combined with the eight static parameters
``[m, c, k, x_0, v_0, kx_0, cv_0, a_0]``, the feature dataset has a varying
column count: 8 + 5 = 13 (envelope), 8 + 10 = 18 (rms_kurt), 8 + 15 = 23
(rms_kurt_sc).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from causal_smd.smd import envelope_mean, excess_kurtosis, rms, spectral_centroid

REPRESENTATIONS: tuple[str, ...] = ("envelope", "rms_kurt", "rms_kurt_sc")

CHANNEL_NAMES: tuple[str, ...] = ("x", "v", "kx", "cv", "a")


def _envelope_features(signal: np.ndarray, dt: float) -> tuple[float, ...]:
    return (envelope_mean(signal),)


def _rms_kurt_features(signal: np.ndarray, dt: float) -> tuple[float, ...]:
    return (rms(signal), excess_kurtosis(signal))


def _rms_kurt_sc_features(signal: np.ndarray, dt: float) -> tuple[float, ...]:
    return (rms(signal), excess_kurtosis(signal), spectral_centroid(signal, dt))


_FEATURE_FNS: dict[str, Callable[[np.ndarray, float], tuple[float, ...]]] = {
    "envelope": _envelope_features,
    "rms_kurt": _rms_kurt_features,
    "rms_kurt_sc": _rms_kurt_sc_features,
}


_FEATURE_SUFFIXES: dict[str, tuple[str, ...]] = {
    "envelope": ("env",),
    "rms_kurt": ("rms", "kurt"),
    "rms_kurt_sc": ("rms", "kurt", "sc"),
}


def feature_column_names(representation: str) -> list[str]:
    """Return the static-feature column names for the chosen representation.

    Always prefixed with the eight static-parameter columns so this matches
    the static-data CSV column order produced by data generation.
    """
    if representation not in _FEATURE_FNS:
        raise ValueError(
            f"Unknown representation '{representation}'. "
            f"Use one of {REPRESENTATIONS}."
        )
    static_params = ["m", "c", "k", "x_0", "v_0", "kx_0", "cv_0", "a_0"]
    suffixes = _FEATURE_SUFFIXES[representation]
    response_cols = [
        f"{ch}_n_{suffix}" for ch in CHANNEL_NAMES for suffix in suffixes
    ]
    return static_params + response_cols


def compute_response_features(
    response_data: np.ndarray, dt: float, representation: str
) -> np.ndarray:
    """Compute the chosen static representation for each of the five channels.

    *response_data* is an ``(N, 5)`` array of [x, v, kx, cv, a] samples.
    Returns a flat 1D array of length ``5 * len(suffixes)``.
    """
    fn = _FEATURE_FNS[representation]
    out: list[float] = []
    for channel_idx in range(response_data.shape[1]):
        out.extend(fn(response_data[:, channel_idx], dt))
    return np.asarray(out, dtype=float)
