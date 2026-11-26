"""Corpus storage and sample-accurate audio utilities."""

import hashlib
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import soundfile as sf
import yaml
from filelock import FileLock

RATE = 16_000
FRAME = 512
LABELS = ("speech", "music", "silence", "mixed")
VOICE = ("speech", "mixed")


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def config(path):
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if settings["device"] not in ("cpu", "cuda"):
        raise ValueError("device must be cpu or cuda")
    low = settings["minimum_clip_seconds"]
    high = settings["maximum_clip_seconds"]
    if not 5 <= low <= settings["target_clip_seconds"] <= high <= 15:
        raise ValueError("Clip settings must stay within 5–15 seconds.")
    if ( not 0.10 <= settings["minimum_padding_seconds"] <= settings["padding_seconds"] <= 0.20 ):
        raise ValueError("Padding settings must stay within 0.10–0.20 seconds.")
    if not 0 < settings["region_step_seconds"] <= settings["region_window_seconds"]:
        raise ValueError("Region step must be positive and no larger than the window.")
    if settings["batch_size"] < 1 or settings["threads"] < 1:
        raise ValueError("Batch size and thread count must be positive.")
    return settings


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path):
    return Path(path).read_text(encoding="utf-8")


def identifier(*parts):
    material = json.dumps(parts, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(material).hexdigest()[:24]


def sample(seconds):
    value = float(seconds)
    if not np.isfinite(value):
        raise ValueError("Timestamp must be finite.")
    return round(value * RATE)


def seconds(position):
    return position / RATE


def validate_wav(path):
    info = sf.info(path)
    if (info.format, info.samplerate, info.channels, info.subtype) != (
        "WAV",
        RATE,
        1,
        "PCM_16",
    ):
        raise ValueError("Expected a 16 kHz mono PCM16 WAV.")
    if not info.frames:
        raise ValueError("The audio file is empty.")
    return info.frames


def extract_wav(media, output):
    output = Path(output)
    temporary = output.with_suffix(".partial.wav")
    try:
        run = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(media),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(RATE),
                "-c:a",
                "pcm_s16le",
                str(temporary),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if run.returncode:
            raise RuntimeError(run.stderr.strip() or "FFmpeg failed.")
        frames = validate_wav(temporary)
        temporary.replace(output)
        return frames
    finally:
        temporary.unlink(missing_ok=True)


def audio_slice(path, start, end, *, dtype="float32"):
    with sf.SoundFile(path) as audio:
        audio.seek(start)
        return audio.read(end - start, dtype=dtype)


class Corpus:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def directory(self, key):
        if not re.fullmatch(r"[a-f0-9]{24}", str(key)):
            raise ValueError("Select a source.")
        return self.root / key

    def lock(self, key):
        directory = self.directory(key)
        directory.mkdir(parents=True, exist_ok=True)
        return FileLock(str(directory / ".write.lock"), timeout=1)

    def load(self, key):
        path = self.directory(key) / "state.json"
        return json.loads(read_json(path))

    def save(self, state):
        atomic_json(self.directory(state["id"]) / "state.json", state)

    def sources(self):
        return [
            json.loads(read_json(path))
            for path in sorted(self.root.glob("*/state.json"))
        ]


def audit(state, actor, action, before, after):
    actor = str(actor or "").strip()
    if not actor:
        raise ValueError("Enter the annotator’s name.")
    state["audit"].append(
        {
            "time_utc": stamp(),
            "actor": actor,
            "action": action,
            "before": before,
            "after": after,
        }
    )
