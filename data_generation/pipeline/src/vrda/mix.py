import numpy as np

from vrda.level import active_power


def mix(speech: np.ndarray, noise: np.ndarray, snr_db: float, fs: int, ceiling: float, reference=None, watch=()):
    """Scale noise so speech (P.56 active level) is `snr_db` above `reference`; return (mixture, speech, noise).

    `reference` is the part of `noise` the SNR is defined against (default: all of it), e.g. the
    continuous background, so loud transient events on top do not push the background down.

    Anti-clipping lowers the speech (never np.clip) and sets the noise again for that level: P.56 has
    absolute thresholds, so a quieter talker does not measure exactly `k^2` quieter, and scaling both by one
    factor would leave the SNR off by up to a dB. Repeated until nothing is over `ceiling`. The peak is taken
    over all three because each is written to disk (a stem can exceed full scale where the other cancels it
    in the mixture), and over the `watch` parts of the noise (other voices, written as their own stem).
    The mixture is recomputed as speech + noise so additivity is bit-exact.
    """
    if len(speech) != len(noise):
        raise ValueError(f"length mismatch: speech {len(speech)} vs noise {len(noise)}")
    speech = np.asarray(speech, dtype=np.float64)
    noise = np.asarray(noise, dtype=np.float64)

    noise_power = np.mean((noise if reference is None else np.asarray(reference, dtype=np.float64)) ** 2)
    if noise_power == 0:
        raise ValueError("noise reference is silent")
    raw = noise
    for _ in range(12):
        gain = np.sqrt(active_power(speech, fs) / noise_power / 10 ** (snr_db / 10))
        noise = raw * gain
        peak = max(np.max(np.abs(speech + noise)), np.max(np.abs(speech)), np.max(np.abs(noise)),
                   *(np.max(np.abs(np.asarray(w) * gain)) for w in watch))
        if peak <= ceiling:
            break
        speech = speech * (ceiling / peak * 0.999)
    else:
        raise ValueError("anti-clipping did not converge")
    return speech + noise, speech, noise
