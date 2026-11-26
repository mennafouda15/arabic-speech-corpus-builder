"""yt-dlp acquisition with explicit provenance and minimum duration checks."""

import math
from urllib.parse import urlsplit

from .core import RATE, audit, extract_wav, identifier, stamp, validate_wav


def acquire(corpus, url, dialect, permission, settings, *, preview=False, actor=None):
    import yt_dlp

    if urlsplit(url).scheme not in ("http", "https") or not urlsplit(url).hostname:
        raise ValueError("Enter an http or https video URL.")
    if not dialect.strip():
        raise ValueError("Enter the source dialect.")
    if not str(actor or "").strip():
        raise ValueError("Enter the annotator’s name.")
    options = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": False,
        "retries": 4,
        "fragment_retries": 4,
        "socket_timeout": 25,
        "js_runtimes": {"deno": {}},
    }
    with yt_dlp.YoutubeDL(options) as provider:
        info = provider.extract_info(url, download=False)
    duration = float(info.get("duration") or 0)
    if (
        not math.isfinite(duration)
        or duration <= 0
        or info.get("is_live")
        or not info.get("id")
    ):
        raise ValueError("Use a distinct, completed video with a known duration.")
    if not preview and duration < max(3600, settings["minimum_source_seconds"]):
        raise ValueError(
            f"Source is only {duration:.1f} seconds. Use a video at least one hour long."
        )
    key = identifier(info.get("extractor_key", ""), info["id"])
    with corpus.lock(key):
        directory = corpus.directory(key)
        state_path = directory / "state.json"
        source = {
            "provider_id": info["id"],
            "extractor": info.get("extractor_key"),
            "url": info.get("webpage_url") or url,
            "submitted_url": url,
            "title": info.get("title"),
            "creator": info.get("channel")
            or info.get("uploader")
            or info.get("creator"),
            "upload_date": info.get("upload_date"),
            "provider_duration_s": duration,
            "license": info.get("license") or None,
            "permission_notes": permission.strip(),
            "dialect": dialect.strip(),
            "preview": bool(preview),
            "retrieved_at_utc": stamp(),
        }
        if state_path.exists():
            state = corpus.load(key)
            before = state["source"].copy()
            state["source"].update(
                dialect=source["dialect"], permission_notes=source["permission_notes"]
            )
            if before != state["source"]:
                audit(state, actor, "source_metadata", before, state["source"].copy())
        else:
            state = {
                "id": key,
                "source": source,
                "frames": 0,
                "stage": "metadata",
                "regions": [],
                "pauses": [],
                "segments": [],
                "gaps": [],
                "boundary_reviews": {},
                "audit": [],
                "evaluations": [],
            }
            audit(state, actor, "source_registered", None, source.copy())
        corpus.save(state)
        wav = directory / "audio.wav"
        if wav.exists():
            frames = validate_wav(wav)
        else:
            media = next(
                (
                    path
                    for path in sorted(directory.glob("video.*"))
                    if path.suffix
                    in (".mp4", ".mkv", ".webm", ".mov", ".flv", ".avi", ".m4v")
                ),
                None,
            )
            if media is None:
                options.update(
                    outtmpl=str(directory / "video.%(ext)s"),
                    format="bv*+ba/b",
                    merge_output_format="mkv",
                )
                with yt_dlp.YoutubeDL(options) as provider:
                    downloaded = provider.extract_info(source["url"], download=True)
                    media = directory / f"video.{downloaded['ext']}"
                if not media.is_file():
                    raise RuntimeError("Downloaded video could not be located.")
            frames = extract_wav(media, wav)
        if not state["source"]["preview"] and frames < 3600 * RATE:
            raise ValueError("The actual extracted audio is shorter than one hour.")
        if state["frames"] and state["frames"] != frames:
            raise ValueError(
                "The source audio length changed. Restore the original audio before continuing."
            )
        state["frames"] = frames
        if state["stage"] == "metadata":
            state["stage"] = "audio"
        corpus.save(state)
    return key
