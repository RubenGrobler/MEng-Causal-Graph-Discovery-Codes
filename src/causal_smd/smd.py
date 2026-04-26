"""Spring-mass-damper simulation, signal envelope, and time-series features.

All numerical values come from the thesis equations:

- ODE: see eq:smd_gov, eq:smd_rearranged
- Envelope: Hilbert transform analytic-signal magnitude (eq:envelope)
- RMS: eq:rms_feature
- Excess kurtosis: eq:excess_kurtosis (Fisher's definition, BIASED moments)
- Spectral centroid: eq:spectral_centroid (mean-centred, DC bin zeroed)

The kurtosis convention is critical: the thesis equation is the **biased**
sample (population) form, which is exactly
``scipy.stats.kurtosis(x, fisher=True, bias=True)``. Both arguments are
passed explicitly so a future scipy default change cannot silently shift
the feature distribution and ripple into every downstream causal-discovery
result.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import odeint
from scipy.signal import hilbert
from scipy.stats import kurtosis as _scipy_kurtosis


def smd_ode(state: list[float], t: float, m: float, c: float, k: float) -> list[float]:
    """Free-vibrating spring-mass-damper ODE: m*x'' + c*x' + k*x = 0.

    State X = [x, v]. Returns [dx/dt, dv/dt].
    """
    x, v = state
    return [v, (-c * v - k * x) / m]


def solve_smd_system(
    m: float,
    c: float,
    k: float,
    t: np.ndarray,
    initial_conditions: tuple[float, float],
) -> np.ndarray:
    """Integrate the spring-mass-damper ODE on the time grid *t*.

    Returns an ``(N, 5)`` array with columns
    ``[x, v, k*x, c*v, a]`` (a = -(c*v + k*x) / m).
    """
    sol = odeint(smd_ode, initial_conditions, t, args=(m, c, k))
    x = sol[:, 0]
    v = sol[:, 1]
    kx = k * x
    cv = c * v
    a = (-cv - kx) / m
    return np.column_stack([x, v, kx, cv, a])


def hilbert_envelope(signal: np.ndarray) -> np.ndarray:
    """Magnitude of the analytic signal via the Hilbert transform."""
    return np.abs(hilbert(signal))


def envelope_mean(signal: np.ndarray, transient_skip_fraction: float = 0.2) -> float:
    """Mean of the Hilbert envelope, skipping a transient prefix.

    Matches ``codes/data_generation/smd_model.py::get_envelope_and_amplitude``
    so feature values remain comparable with thesis figures.
    """
    env = hilbert_envelope(signal)
    skip = int(len(env) * transient_skip_fraction)
    return float(np.mean(env[skip:]))


def rms(signal: np.ndarray) -> float:
    """Root mean square (eq:rms_feature)."""
    return float(np.sqrt(np.mean(np.asarray(signal, dtype=float) ** 2)))


def excess_kurtosis(signal: np.ndarray) -> float:
    """Sample excess kurtosis, Fisher definition with biased (population) moments.

    This is exactly ``scipy.stats.kurtosis(x, fisher=True, bias=True)``. Do
    NOT change either flag without updating the thesis (see eq:excess_kurtosis).
    """
    return float(_scipy_kurtosis(np.asarray(signal, dtype=float), fisher=True, bias=True))


def spectral_centroid(signal: np.ndarray, dt: float) -> float:
    """Spectral centroid (eq:spectral_centroid).

    The signal is mean-centred before FFT and the DC bin is zeroed so the
    centroid reflects oscillatory energy only. Returns 0.0 when the spectrum
    has no energy (e.g. a constant signal).
    """
    x = np.asarray(signal, dtype=float)
    x = x - np.mean(x)
    freqs = np.fft.rfftfreq(len(x), d=dt)
    mags = np.abs(np.fft.rfft(x))
    if mags.size == 0:
        return 0.0
    mags[0] = 0.0
    total = float(np.sum(mags))
    if total == 0.0:
        return 0.0
    return float(np.sum(freqs * mags) / total)
