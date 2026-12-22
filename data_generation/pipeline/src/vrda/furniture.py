"""Furniture as axis-aligned boxes in a shoebox room: where it stands, and where things sit on it.

A layout is drawn once per sample (from the scene's own random stream) and carried in the recipe as
plain numbers - `{name, lo, hi, surface, side}` per piece - so the renderer and the sampler need nothing
but the recipe. What a piece does to the sound is in vrda.acoustics.furnish; here is only geometry.

`size_m` is [along the wall, out from the wall, height]. `side` is the wall a piece has its back to:
0 = y=0, 1 = y=max, 2 = x=0, 3 = x=max, None for a piece standing free in the room.
"""
import numpy as np

OVERLAP_GAP_M = 0.03     # two pieces may stand this close (a nightstand against the bed)


def uniform(rng, lo_hi) -> float:          # as vrda.sampler.uniform (which imports this module)
    return round(float(rng.uniform(*lo_hi)), 4)


def vec(values) -> list:
    return [round(float(v), 4) for v in values]


def _box(side, along: float, width: float, depth: float, height: float, dims) -> tuple:
    """(lo, hi) of a piece `width` wide with its back on wall `side`, starting `along` the wall."""
    if side == 0:
        return [along, 0.0, 0.0], [along + width, depth, height]
    if side == 1:
        return [along, dims[1] - depth, 0.0], [along + width, dims[1], height]
    if side == 2:
        return [0.0, along, 0.0], [depth, along + width, height]
    return [dims[0] - depth, along, 0.0], [dims[0], along + width, height]


def _wall_length(side: int, dims) -> float:
    return dims[0] if side in (0, 1) else dims[1]


def _propose(rule: str, size, dims, placed: list, rng):
    width, depth, height = size
    if rule == "wall":
        side = int(rng.integers(4))
        room = _wall_length(side, dims) - width
        if room <= 0:
            return None
        return (side, *_box(side, float(rng.uniform(0, room)), width, depth, height, dims))
    if rule.startswith(("beside:", "front:")):
        kind, name = rule.split(":", 1)
        anchor = next((b for b in placed if b["name"] == name), None)
        if anchor is None or anchor["side"] is None:
            return None
        side, lo, hi = anchor["side"], anchor["lo"], anchor["hi"]
        axis = 0 if side in (0, 1) else 1                     # the axis running along the wall
        if kind == "beside":
            along = (hi[axis] + OVERLAP_GAP_M) if rng.integers(2) else (lo[axis] - OVERLAP_GAP_M - width)
            return (side, *_box(side, along, width, depth, height, dims))
        # front: out from the anchor's front face by a walking-free gap, centred on it
        gap = float(rng.uniform(0.35, 0.6))
        centre = (lo[axis] + hi[axis]) / 2 + float(rng.uniform(-0.1, 0.1))
        out = hi[1 - axis] + gap if side in (0, 2) else lo[1 - axis] - gap - depth
        box_lo, box_hi = [0.0, 0.0, 0.0], [0.0, 0.0, height]
        box_lo[axis], box_hi[axis] = centre - width / 2, centre + width / 2
        box_lo[1 - axis], box_hi[1 - axis] = out, out + depth
        return (None, box_lo, box_hi)
    if rule == "free":
        w, d = (width, depth) if rng.integers(2) else (depth, width)
        clear = 0.6
        if dims[0] - 2 * clear - w <= 0 or dims[1] - 2 * clear - d <= 0:
            return None
        x, y = float(rng.uniform(clear, dims[0] - clear - w)), float(rng.uniform(clear, dims[1] - clear - d))
        return (None, [x, y, 0.0], [x + w, y + d, height])
    raise ValueError(f"unknown furniture placement {rule!r}")


def _overlaps(lo, hi, other: dict, gap: float) -> bool:
    return all(lo[a] < other["hi"][a] + gap and hi[a] > other["lo"][a] - gap for a in range(2))


def layout(names: list, catalogue: dict, dims, rng, tries: int = 40) -> list:
    """Place `names` in order; a piece that finds no free spot after `tries` is left out."""
    placed = []
    for name in names:
        spec = catalogue[name]
        size = [uniform(rng, r) for r in spec["size_m"]]
        for _ in range(tries):
            cand = _propose(spec["place"], size, dims, placed, rng)
            if cand is None:
                continue
            side, lo, hi = cand
            if min(lo[:2]) < 0 or hi[0] > dims[0] or hi[1] > dims[1] or hi[2] > dims[2] - 0.3:
                continue
            if any(_overlaps(lo, hi, b, OVERLAP_GAP_M) for b in placed):
                continue
            placed.append({"name": name, "lo": vec(lo), "hi": vec(hi), "surface": spec["surface"], "side": side})
            break
    return placed


def find(boxes: list, name: str):
    return next((b for b in boxes or [] if b["name"] == name), None)


def top_region(box: dict, inset: float = 0.08, lift=(0.03, 0.08)) -> list:
    """region_m on top of a piece: something lying on it (a phone on the nightstand)."""
    lo, hi = box["lo"], box["hi"]
    pad = [min(inset, (hi[a] - lo[a]) / 3) for a in range(2)]
    return [[round(lo[0] + pad[0], 4), round(hi[0] - pad[0], 4)], [round(lo[1] + pad[1], 4), round(hi[1] - pad[1], 4)],
            [round(hi[2] + lift[0], 4), round(hi[2] + lift[1], 4)]]


def front_region(box: dict, dims, reach=(0.05, 0.25)) -> list:
    """region_m just in front of a piece, below its top: a sound made by the piece itself (an oven in the
    counter, a toilet cistern). A free-standing piece has no front; its +y face is used."""
    lo, hi, side = box["lo"], box["hi"], box["side"]
    top = max(hi[2] - 0.05, 0.25)
    if side in (0, None):
        y = [hi[1] + reach[0], min(hi[1] + reach[1], dims[1] - 0.3)]
        return [[lo[0], hi[0]], [round(y[0], 4), round(y[1], 4)], [0.2, round(top, 4)]]
    if side == 1:
        return [[lo[0], hi[0]], [round(max(lo[1] - reach[1], 0.3), 4), round(lo[1] - reach[0], 4)], [0.2, round(top, 4)]]
    if side == 2:
        return [[round(hi[0] + reach[0], 4), round(min(hi[0] + reach[1], dims[0] - 0.3), 4)], [lo[1], hi[1]], [0.2, round(top, 4)]]
    return [[round(max(lo[0] - reach[1], 0.3), 4), round(lo[0] - reach[0], 4)], [lo[1], hi[1]], [0.2, round(top, 4)]]


def inside(point, boxes: list, gap: float = 0.0) -> bool:
    """Is a point within any piece (grown by `gap`)?"""
    p = np.asarray(point, dtype=float)
    return any(np.all(p >= np.asarray(b["lo"]) - gap) and np.all(p <= np.asarray(b["hi"]) + gap) for b in boxes or [])
