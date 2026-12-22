"""Sound propagation from a source position to the mic.

Outdoor: image-source model over reflecting planes (ground, building facades), per-path
1/r spreading, propagation delay (Doppler for moving sources) and ISO 9613-1 air absorption.
Indoor: shoebox image-source RIRs from pyroomacoustics.
All paths are normalised so the direct sound has gain 1/r (r in metres), indoor and outdoor alike.
"""
import numpy as np
import pyroomacoustics as pra
from scipy.signal import butter, fftconvolve, istft, sosfilt, stft

STFT_FRAME = 512  # ~32 ms at 16 kHz: fine enough to track a moving source's distance


def speed_of_sound(temp_c: float) -> float:
    return 331.3 * np.sqrt(1 + temp_c / 273.15)


def air_absorption_db_per_m(freqs: np.ndarray, temp_c: float, humidity_pct: float, pressure_kpa: float) -> np.ndarray:
    """ISO 9613-1 atmospheric absorption coefficient (dB/m)."""
    t, t0, t01, pr = temp_c + 273.15, 293.15, 273.16, 101.325
    pa = pressure_kpa / pr
    h = humidity_pct * 10 ** (-6.8346 * (t01 / t) ** 1.261 + 4.6151) / pa
    fr_o = pa * (24 + 4.04e4 * h * (0.02 + h) / (0.391 + h))
    fr_n = pa * (t / t0) ** -0.5 * (9 + 280 * h * np.exp(-4.170 * ((t / t0) ** (-1 / 3) - 1)))
    f2 = freqs**2
    return 8.686 * f2 * (1.84e-11 / pa * (t / t0) ** 0.5 + (t / t0) ** -2.5 * (
        0.01275 * np.exp(-2239.1 / t) / (fr_o + f2 / fr_o) + 0.1068 * np.exp(-3352.0 / t) / (fr_n + f2 / fr_n)))


def image_sources(positions: np.ndarray, planes: list, mic: np.ndarray) -> list:
    """Direct path plus first-order mirror images: [(positions (n,3), reflection gain)].

    A plane only reflects what is on the microphone's own side of it. A source standing behind a
    wall is occluded by that wall, not mirrored in it - and mirroring it anyway would put the image
    in front of the microphone, closer than the source itself, so a distant sound would come out
    louder than a near one.
    """
    paths = [(positions, 1.0)]
    for plane in planes:
        axis = "xyz".index(plane["axis"])
        side = np.sign(mic[axis] - plane["pos"]) or 1.0
        facing = np.sign(positions[:, axis] - plane["pos"]) == side
        if not facing.any():
            continue
        mirrored = positions.copy()
        mirrored[:, axis] = 2 * plane["pos"] - positions[:, axis]
        paths.append((mirrored, plane["reflection"] * facing))
    return paths


def apply_air_absorption(y: np.ndarray, dist: np.ndarray, fs: int, env: dict) -> np.ndarray:
    """Time-varying low-pass: each STFT frame is attenuated by alpha(f) * distance at that frame."""
    freqs, _, spec = stft(y, fs, nperseg=STFT_FRAME)
    alpha = air_absorption_db_per_m(freqs, env["temperature_c"], env["humidity_pct"], env["pressure_kpa"])
    frame_dist = np.interp(np.arange(spec.shape[1]) * STFT_FRAME // 2, np.arange(len(dist)), dist)
    spec *= 10 ** (-np.outer(alpha, frame_dist) / 20)
    return istft(spec, fs, nperseg=STFT_FRAME)[1][:len(y)]


def propagate_outdoor(x: np.ndarray, start: np.ndarray, velocity: np.ndarray, mic: np.ndarray,
                      fs: int, env: dict) -> np.ndarray:
    """x: dry source signal on the scene timeline. The source moves linearly from `start` at `velocity` (m/s)."""
    n = np.arange(len(x))
    positions = start + np.outer(n / fs, velocity)
    c = speed_of_sound(env["temperature_c"])
    y = np.zeros(len(x))
    for path_pos, gain in image_sources(positions, env["planes"], mic):
        dist = np.maximum(np.linalg.norm(path_pos - mic, axis=1), env["min_distance_m"])
        delayed = np.interp(n - dist / c * fs, n, x, left=0.0, right=0.0)  # variable delay -> Doppler
        y += apply_air_absorption(gain * delayed / dist, dist, fs, env)
    return y


def indoor_rirs(env: dict, mic: np.ndarray, sources: list, fs: int) -> list:
    """One RIR per source position; the direct path is already 1/r, like the outdoor model.

    pyroomacoustics 0.10 (pinned) returns RIRs whose direct path carries 1/r, not 1/(4 pi r) as
    older releases did. Multiplying by 4 pi on top made every source in a room 22 dB too loud - hidden
    while every source went through the room, obvious once a diffuse bed did not.
    """
    absorption, max_order = pra.inverse_sabine(env["rt60_s"], env["dims_m"])
    room = pra.ShoeBox(env["dims_m"], fs=fs, materials=pra.Material(absorption),
                       max_order=min(max_order, env["max_order"]), air_absorption=True)
    for pos in sources:
        room.add_source(pos)
    room.add_microphone(mic)
    room.compute_rir()
    return [np.asarray(rir) for rir in room.rir[0]]


def segment_hits_box(a: np.ndarray, b: np.ndarray, lo, hi, shrink: float = 0.01) -> bool:
    """Does the straight path a -> b pass through the box (slab test)? The box is shrunk a little so
    a phone lying on a table top does not count as inside the table."""
    lo, hi = np.asarray(lo) + shrink, np.asarray(hi) - shrink
    d = b - a
    t0, t1 = 0.0, 1.0
    for axis in range(3):
        if abs(d[axis]) < 1e-12:
            if a[axis] < lo[axis] or a[axis] > hi[axis]:
                return False
            continue
        ta, tb = sorted(((lo[axis] - a[axis]) / d[axis], (hi[axis] - a[axis]) / d[axis]))
        t0, t1 = max(t0, ta), min(t1, tb)
        if t0 > t1:
            return False
    return True


def _add_path(rir: np.ndarray, delay: float, gain: float) -> np.ndarray:
    """Add one path to an RIR the way pyroomacoustics builds its own: a windowed-sinc fractional delay
    centred `frac_delay_length // 2` samples after the arrival time."""
    taps = pra.fractional_delay(delay - np.floor(delay))
    start = int(np.floor(delay))
    if start + len(taps) > len(rir):
        rir = np.concatenate([rir, np.zeros(start + len(taps) - len(rir))])
    rir[start:start + len(taps)] += gain * taps
    return rir


def furnish(rir: np.ndarray, src, mic, boxes: list, fs: int, cfg: dict) -> np.ndarray:
    """What the furniture adds to a shoebox RIR (pyroomacoustics' own obstacle handling in 0.10 is
    unreliable, so the shoebox keeps the room and this layer adds the pieces in it):

    - occlusion: a piece standing across the straight path takes `loss_db` off the direct sound and
      its top end (diffraction round the edge), leaving the room's reflections as they are;
    - top surfaces: a table, a bed or a counter top below both source and mic reflects one more
      specular path, weaker and duller for a soft surface.
    """
    src, mic = np.asarray(src, dtype=float), np.asarray(mic, dtype=float)
    c = pra.constants.get("c")
    rir = np.array(rir, dtype=float)
    direct = np.linalg.norm(src - mic)
    if any(segment_hits_box(src, mic, b["lo"], b["hi"]) for b in boxes):
        occ = cfg["occlusion"]
        half = pra.constants.get("frac_delay_length") // 2
        start = max(int(np.floor(direct / c * fs)), 0)
        stop = min(start + 2 * half + 1, len(rir))
        segment = rir[start:stop].copy()
        rir[start:stop] -= segment
        lowpass = butter(2, occ["cutoff_hz"], btype="lowpass", fs=fs, output="sos")
        shadowed = sosfilt(lowpass, np.concatenate([segment, np.zeros(64)])) * 10 ** (-occ["loss_db"] / 20)
        if start + len(shadowed) > len(rir):
            rir = np.concatenate([rir, np.zeros(start + len(shadowed) - len(rir))])
        rir[start:start + len(shadowed)] += shadowed
    for box in boxes:
        top = box["hi"][2]
        if src[2] <= top or mic[2] <= top:
            continue
        image = np.array([src[0], src[1], 2 * top - src[2]])
        t = (top - image[2]) / (mic[2] - image[2])
        hit = image + t * (mic - image)
        lo, hi = box["lo"], box["hi"]
        if not (lo[0] <= hit[0] <= hi[0] and lo[1] <= hit[1] <= hi[1]):
            continue
        if any(segment_hits_box(src, hit, b["lo"], b["hi"]) or segment_hits_box(hit, mic, b["lo"], b["hi"])
               for b in boxes if b is not box):
            continue
        surface = cfg["surfaces"][box["surface"]]
        dist = max(np.linalg.norm(mic - image), cfg.get("min_distance_m", 0.05))
        path = _add_path(np.zeros(1), dist / c * fs, surface["reflection"] / dist)
        if "cutoff_hz" in surface:
            path = sosfilt(butter(2, surface["cutoff_hz"], btype="lowpass", fs=fs, output="sos"),
                           np.concatenate([path, np.zeros(64)]))
        if len(path) > len(rir):
            rir = np.concatenate([rir, np.zeros(len(path) - len(rir))])
        rir[:len(path)] += path
    return rir


def convolve(x: np.ndarray, rir: np.ndarray) -> np.ndarray:
    return fftconvolve(x, rir)[:len(x)]


def walking_mic(x: np.ndarray, fs: int, walk: dict) -> np.ndarray:
    """A microphone carried by someone walking.

    Mouth-to-mic distance rises and falls with the stride, so the level ripples at about one cycle
    per step; as the head turns away the microphone is off its axis and loses the top end. Both are
    modelled together from one slow oscillation, with `swing` at +1 when the talker is closest and
    facing the mic and -1 when furthest and turned away.
    """
    n = np.arange(len(x)) / fs
    swing = np.sin(2 * np.pi * walk["rate_hz"] * n + walk["phase_rad"])
    gain = 10 ** (walk["depth_db"] * (swing - 1) / 40)          # 0 dB at the near point, -depth at the far
    muffled = sosfilt(butter(2, walk["offaxis_cutoff_hz"], btype="lowpass", fs=fs, output="sos"), x)
    blend = np.clip(-swing, 0.0, 1.0) * walk["offaxis_mix"]     # only when turned away
    return gain * ((1 - blend) * x + blend * muffled)


def shape_source(x: np.ndarray, fs: int, src: dict) -> np.ndarray:
    """What a sound has been through before it enters the room.

    A public-address loudspeaker passes roughly the telephone band. A wall, door or window lets the
    low end through and stops most of the rest; its broadband loss is applied with the level, this
    is only the change of colour.
    """
    if "loudspeaker" in src:
        band = [src["loudspeaker"]["low_hz"], src["loudspeaker"]["high_hz"]]
        x = sosfilt(butter(4, band, btype="bandpass", fs=fs, output="sos"), x)
    if "transmission" in src:
        x = sosfilt(butter(2, src["transmission"]["cutoff_hz"], btype="lowpass", fs=fs, output="sos"), x)
    return x


def mic_response(x: np.ndarray, fs: int, highpass_hz: float) -> np.ndarray:
    """Phone mic: strong low-cut, everything else flat."""
    return sosfilt(butter(2, highpass_hz, btype="highpass", fs=fs, output="sos"), x)
