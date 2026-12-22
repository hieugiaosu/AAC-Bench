"""ITU-T P.56 method B active speech level."""
import numpy as np
from scipy.signal import lfilter

# Constants fixed by the P.56 standard (not tunable pipeline parameters).
TIME_CONSTANT_S = 0.03
HANGOVER_S = 0.2
MARGIN_DB = 15.9
THRESHOLDS = 2.0 ** np.arange(-16, 1)  # envelope thresholds for float audio in [-1, 1]


def active_power(x: np.ndarray, fs: int) -> float:
    """Mean power over the samples P.56 considers speech-active."""
    x = np.asarray(x, dtype=np.float64)
    g = np.exp(-1.0 / (fs * TIME_CONSTANT_S))
    envelope = lfilter([1 - g], [1, -g], lfilter([1 - g], [1, -g], np.abs(x)))  # two-stage smoothing

    # A sample is active if the envelope reached the threshold within the last `hangover` samples.
    hangover = int(round(HANGOVER_S * fs))
    above = (envelope[None, :] >= THRESHOLDS[:, None]).astype(np.int64)
    csum = np.cumsum(above, axis=1)
    lagged = np.zeros_like(csum)
    lagged[:, hangover + 1:] = csum[:, :-(hangover + 1)]
    active_count = np.count_nonzero(csum - lagged, axis=1)

    energy = np.sum(x**2)
    valid = active_count > 0
    if energy == 0 or not valid.any():
        raise ValueError("signal has no active speech")
    level_db = 10 * np.log10(energy / active_count[valid])
    delta = level_db - 20 * np.log10(THRESHOLDS[valid])  # decreases as threshold rises

    j = int(np.argmax(delta <= MARGIN_DB))
    if delta[j] > MARGIN_DB or j == 0:  # no crossing inside the threshold range
        return 10 ** (level_db[j] / 10)
    t = (delta[j - 1] - MARGIN_DB) / (delta[j - 1] - delta[j])
    return 10 ** ((level_db[j - 1] + t * (level_db[j] - level_db[j - 1])) / 10)


def event_level(x: np.ndarray, fs: int) -> float:
    """Active level of a non-speech layer, or its plain mean power when it is too sparse for P.56
    to find an active stretch (a single tap, say)."""
    try:
        return active_power(x, fs)
    except ValueError:
        return float(np.mean(x**2))
