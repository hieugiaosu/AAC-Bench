"""Benchmark samples, read from an AAC-Bench release (metadata.jsonl + the audio stems next to it).

Everything a run needs per sample is derived here, so the runner only needs the metadata file:
the three stems (mixture = the whole scene, speech = only the user, noise = everything but the user),
the user's words, the scene written out as text for the text conditions, the benchmark labels, and the
sounds the scene is built on (for the perception probe).

The written scene is the release's own `description` made neutral: the phrases that interpret loudness
("loud enough to drown out normal speech", "very quiet") and the user's emotion tags are removed, and the
setting is the room type, not the scenario's wording ("bedroom", not "bedroom at night") - a text model
should get what a listener could hear, not a hint at the label.
"""
import json
import re
from pathlib import Path

POLICIES = ("initiative", "verbosity", "delivery", "addressee", "disclosure")
LEVELS = {
    "initiative": ("Normal", "Notify", "Interrupt"),
    "verbosity": ("Normal", "Brief"),
    "delivery": ("Normal", "Quiet", "Loud"),
    "addressee": ("Respond", "Confirm", "Yield"),
    "disclosure": ("Full", "Discreet"),
}
DEFAULT = {p: levels[0] for p, levels in LEVELS.items()}
STEMS = ("mixture", "speech", "noise")

# Added for variety only; they never decide a label, so they are not "key" sounds.
DECOR = {"train_horn", "boat_horn", "clock_sound", "keyboard_typing"}

_USER = re.compile(r'At (?P<t>[\d.]+) s, the user says(?P<to> to the assistant)?(?: \((?P<emo>[^)]*)\))?: "(?P<text>[^"]*)"')
_USER_SOUND = re.compile(r"At (?P<t>[\d.]+) s, the user makes a sound: (?P<what>[^.]*)\.")
_SETTING = re.compile(r"^Setting: [^.]*\.")
_LOUDNESS = re.compile(r", (loud enough to drown out normal speech|very quiet)")


def is_announcement(beat: dict) -> bool:
    return "announce" in beat.get("speaker", "").lower()


def neutral(description: str, room: str) -> str:
    text = _SETTING.sub(f"Setting: {room.replace('_', ' ')}.", description.strip())
    text = _LOUDNESS.sub("", text)
    return _USER.sub(lambda m: f'At {m["t"]} s, the user says{m["to"] or ""}: "{m["text"]}"', text)


def environment_only(description: str, room: str) -> str:
    """The scene without anything the user says or does (their voice is in the audio instead)."""
    text = _USER_SOUND.sub("", _USER.sub("", neutral(description, room)))
    return re.sub(r"\s{2,}", " ", text).strip()


def user_lines(meta: dict) -> list:
    """What the user says, in order: [{t, text, request}]; user sounds too, for the noise-only condition."""
    lines = [{"t": b["start"], "text": b["text"], "request": bool(b.get("request"))}
             for b in meta["scenario"]["timeline"] if b["kind"] == "user"]
    for m in _USER_SOUND.finditer(meta["scenario"]["description"]):
        lines.append({"t": float(m["t"]), "text": f"({m['what']})", "request": False})
    return sorted(lines, key=lambda x: x["t"])


def sounds(meta: dict) -> tuple:
    """(key, present): key = what the labels rest on (events, other voices, announcements - not the user's own
    sounds, not decoration); present = every sound in the recording, with the titles of its recordings, so a
    question never offers as 'absent' something that is in fact audible."""
    user_classes = {s["class"] for s in meta["sources"] if s["role"] == "user_sound"}
    key = []
    for b in meta["scenario"]["timeline"]:
        if b["kind"] == "sound" and b["class"] not in user_classes and b["class"] not in DECOR:
            k = b["class"]
        elif b["kind"] == "voice":
            k = "@announcement" if is_announcement(b) else "@voice"
        else:
            continue
        if k not in key:
            key.append(k)
    present = {}
    for s in meta["sources"]:
        k = s["class"] if s["role"] != "voice" else ("@announcement" if s.get("style") == "announce" else "@voice")
        titles = [seg.get("title") for seg in (s.get("segments") or [s]) if seg.get("title")]
        present.setdefault(k, {"role": s["role"], "recordings": []})
        present[k]["recordings"] = sorted(set(present[k]["recordings"]) | set(titles))
    present["@user"] = {"role": "user", "recordings": []}
    return key, present


def load(metadata: str) -> list:
    """Samples of a release, in file order."""
    path = Path(metadata).resolve()
    root = path.parent
    files = {stem: {p.stem: p for p in (root / stem).glob("*/*.wav")} for stem in STEMS}
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        m = json.loads(line)
        sc, sid = m["scenario"], m["sample_id"]
        key, present = sounds(m)
        items.append({
            "sample_id": sid, "bench_id": sc["id"], "section": sc["section"], "family": sc["section"].split(":")[0],
            "split": sc.get("split"), "pair_group": sc.get("pair_group"), "variant": sc.get("variant"),
            "labels": {p: sc["labels"][p] for p in POLICIES},
            "audio": {stem: str(files[stem][sid]) for stem in STEMS if sid in files[stem]},
            "mixture_sha256": m["audio"]["sha256"]["mixture"], "duration_s": m["audio"]["duration_s"],
            "request": sc["user_request"]["text"], "user_lines": user_lines(m),
            "text_full": neutral(sc["description"], sc["room"]),
            "text_environment": environment_only(sc["description"], sc["room"]),
            "key_sounds": key, "present_sounds": present,
        })
    return items
