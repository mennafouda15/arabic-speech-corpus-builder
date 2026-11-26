"""Create consistent per-video and master corpus archives from a locked snapshot."""

import csv
import json
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import soundfile as sf

from .core import LABELS, RATE, VOICE, atomic_json, audio_slice, seconds, validate_wav
from .orchestrator import effective, features_for
from .segmentation import (
    check_segments,
    padding_measurement,
    quiet_frames,
    review_status,
)

FIELDS = (
    "start",
    "end",
    "label",
    "snr",
    "quality",
    "model_A_transcript",
    "model_B_transcript",
    "final_transcript",
    "status",
    "review_status",
    "automatic_status",
    "segment_id",
    "audio_file",
    "changed_by",
    "changed_at",
    "change_log",
)


def segment_changes(state, row):
    """Return only audit events associated with this clip or its region/edges.

    Before/after payloads retain their original audit schema (times in samples).
    The CSV start/end columns themselves are always seconds.
    """
    def references(value):
        if isinstance(value, dict):
            return value.get("id") == row["id"] or any(
                references(item) for item in value.values()
            )
        if isinstance(value, list):
            return any(references(item) for item in value)
        return False

    def overlaps(value):
        if isinstance(value, list):
            return any(overlaps(item) for item in value)
        return isinstance(value, dict) and "start" in value and "end" in value and (
            max(value["start"], row["start"]) < min(value["end"], row["end"])
        )

    changes = []
    for item in state.get("audit", []):
        before, after = item.get("before"), item.get("after")
        action = item.get("action", "")
        related = references(before) or references(after)
        if action in ("Label or approve", "Move right edge", "Split region"):
            related = related or overlaps(before) or overlaps(after)
        if action in ("boundary_approved", "boundary_rejected"):
            related = related or (before or {}).get("sample") in (
                row["start"], row["end"]
            )
        if related:
            changes.append({
                "changed_at": item.get("time_utc", ""),
                "changed_by": item.get("actor", ""),
                "action": action,
                "before": before,
                "after": after,
            })
    return changes


def review_columns(state, row):
    """Project existing decisions into the supplied review CSV vocabulary."""
    changes = segment_changes(state, row)
    latest = changes[-1] if changes else {}
    status = row["transcript_status"]
    snr = row.get("snr") or {}
    automatic = row.get("asr", {}).get("comparison", {}).get("outcome", "")
    return {
        "start": seconds(row["start"]),
        "end": seconds(row["end"]),
        # Keep one consistent estimator rather than mixing energy and WADA values.
        "snr": snr.get("energy_db"),
        "model_A_transcript": row.get("asr", {}).get("whisper", ""),
        "model_B_transcript": row.get("asr", {}).get("mms", ""),
        "status": {
            "accepted_auto": "accepted",
            "accepted_manual": "accepted",
            "difficult_reviewed": "difficult",
        }.get(status, status),
        "review_status": (
            "accepted" if status == "accepted_manual" else
            "reviewed" if status == "difficult_reviewed" else
            "edited" if changes else "automatic"
        ),
        "automatic_status": {
            "accepted_auto": "accepted",
            "different_minor": "human_choice",
            "needs_choice": "human_choice",
        }.get(automatic, automatic),
        "changed_by": latest.get("changed_by", ""),
        "changed_at": latest.get("changed_at", ""),
        "change_log": json.dumps(changes, ensure_ascii=False, allow_nan=False),
    }


def validation(state, settings):
    rows = state["segments"]
    check_segments(rows, state["frames"], settings)
    cursor = 0
    for region in state["regions"]:
        if (
            region["start"] != cursor
            or region["end"] <= cursor
            or region["label"] not in LABELS
        ):
            raise ValueError("Region timeline has a gap, overlap or invalid label.")
        if not 0 <= region["confidence"] <= 1:
            raise ValueError("Region confidence outside [0, 1].")
        cursor = region["end"]
    if cursor != state["frames"]:
        raise ValueError("The region timeline does not cover the source.")
    voice = [row for row in rows if row["label"] in VOICE]
    points = {position for row in rows for position in (row["start"], row["end"])}
    return {
        "stage": state["stage"],
        "clips": len(rows),
        "voiced_clips": len(voice),
        "low_confidence_regions": sum(
            r.get("low_confidence", False) for r in state["regions"]
        ),
        "automatic_cuts": sum(
            review_status(state, point) == "automatic" for point in points
        ),
        "rejected_cuts": sum(
            review_status(state, point) == "rejected" for point in points
        ),
        "uncovered_intervals": len(state["gaps"]),
        "uncovered_seconds": sum(seconds(r["end"] - r["start"]) for r in state["gaps"]),
        "uncertain_snr": sum(
            bool(r["snr"] and r["snr"].get("uncertain")) for r in voice
        ),
        "snr_missing": sum(r["snr"] is None for r in voice),
        "asr_missing": sum(
            not all(k in r["asr"] for k in ("whisper", "mms", "comparison"))
            for r in voice
        ),
        "transcripts_missing": sum(
            r["transcript_status"] == "not_processed" for r in voice
        ),
        "automatic_selections": sum(
            r["transcript_status"] == "selected_auto" for r in voice
        ),
        "untranscribable_clips": sum(
            r["transcript_status"] == "untranscribable" for r in voice
        ),
        "manual_evaluations": len(state["evaluations"]),
        "error_examples": sum(len(item["errors"]) for item in state["evaluations"]),
    }


def csv_write(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)


def histogram(path, rows):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 3.8), layout="constrained")
    FigureCanvasAgg(fig)
    length, snr = fig.subplots(1, 2)
    length.hist(
        [row["duration_s"] for row in rows], bins=np.arange(5, 16), color="#096887"
    )
    length.set(xlabel="Duration (seconds)", ylabel="Clips", title="Segment lengths")
    series = [
        [r[field] for r in rows if r[field] is not None]
        for field in ("energy_snr_db", "wada_snr_db")
    ]
    if any(series):
        snr.hist(
            series,
            bins=15,
            alpha=0.7,
            label=["Energy", "WADA"],
            color=["#096887", "#b55434"],
        )
        snr.legend()
    snr.set(xlabel="SNR (dB)", ylabel="Clips", title="Valid SNR estimates")
    fig.savefig(path, dpi=160)


def snapshot(corpus, state, root, settings, status):
    base = root / state["id"]
    (base / "segments").mkdir(parents=True)
    (base / "transcriptions").mkdir()
    source = state["source"]
    signal = corpus.directory(state["id"]) / "audio.wav"
    gated = quiet_frames(features_for(corpus, state["id"]), settings)
    records = []
    for row in state["segments"]:
        a, b = row["start"], row["end"]
        wav = base / "segments" / f"{row['id']}.wav"
        txt = base / "transcriptions" / f"{row['id']}.txt"
        sf.write(wav, audio_slice(signal, a, b), RATE, subtype="PCM_16")
        if validate_wav(wav) != b - a:
            raise ValueError("Exported audio and timestamps disagree.")
        txt.write_text(row["transcript"], encoding="utf-8")
        snr, asr = row["snr"] or {}, row["asr"]
        comparison = asr.get("comparison", {})
        records.append(
            {
                "video_id": state["id"],
                "segment_id": row["id"],
                **{
                    k: source.get(k)
                    for k in (
                        "title",
                        "creator",
                        "url",
                        "dialect",
                        "license",
                        "permission_notes",
                    )
                },
                "start_sample": a,
                "end_sample": b,
                "start_s": seconds(a),
                "end_s": seconds(b),
                "duration_s": seconds(b - a),
                "label": row["label"],
                "region_confidence": row["region_confidence"],
                "origin": row["origin"],
                "start_review": review_status(state, a),
                "end_review": review_status(state, b),
                **padding_measurement(gated, a, b),
                "energy_snr_db": snr.get("energy_db"),
                "wada_snr_db": snr.get("wada_db"),
                "energy_status": snr.get("energy_status"),
                "wada_status": snr.get("wada_status"),
                "automatic_quality": snr.get("automatic"),
                "quality": effective(snr),
                "quality_review": snr.get("review"),
                "whisper": asr.get("whisper"),
                "mms": asr.get("mms"),
                **{
                    k: comparison.get(k)
                    for k in (
                        "wer_whisper_reference",
                        "cer_whisper_reference",
                        "word_edits",
                    )
                },
                "automatic_transcript_status": comparison.get("outcome"),
                "final_transcript": row["transcript"],
                "transcript_source": row.get(
                    "transcript_source",
                    "manual"
                    if row["transcript_status"]
                    in ("accepted_manual", "difficult_reviewed")
                    else "",
                ),
                "transcript_status": row["transcript_status"],
                "wav_file": wav.relative_to(root).as_posix(),
                "txt_file": txt.relative_to(root).as_posix(),
                "audio_file": wav.relative_to(root).as_posix(),
                **review_columns(state, row),
            }
        )
    local_rows = [
        {
            **r,
            "wav_file": r["wav_file"].split("/", 1)[1],
            "txt_file": r["txt_file"].split("/", 1)[1],
            "audio_file": r["audio_file"].split("/", 1)[1],
        }
        for r in records
    ]
    csv_write(base / "dataset.csv", FIELDS, local_rows)
    metadata = {
        **source,
        "id": state["id"],
        "frames": state["frames"],
        "sample_rate": RATE,
        "audio_duration_s": seconds(state["frames"]),
        "models": state.get("models"),
        "settings": settings,
        "latest_execution_limits": state.get("execution"),
    }
    atomic_json(base / "metadata.json", metadata)
    for name in (
        "regions",
        "pauses",
        "gaps",
        "audit",
        "evaluations",
        "boundary_reviews",
    ):
        atomic_json(base / f"{name}.json", state[name])
    histogram(base / "histograms.png", records)
    values = [r["energy_snr_db"] for r in records if r["energy_snr_db"] is not None]
    voice_total = status["voiced_clips"]
    evaluations = state["evaluations"]
    latest = evaluations[-1] if evaluations else None
    material_changes = 0
    for item in state["audit"]:
        action = item["action"]
        before, after = item["before"], item["after"]
        if action in (
            "move_boundary",
            "Add",
            "Delete",
            "Split at start field",
            "Merge with next",
            "Move right edge",
            "Split region",
            "region_relabelled_clip",
            "region_removed_provisional_clip",
            "exclude_gap",
        ):
            material_changes += 1
        elif action == "Label or approve":
            material_changes += before["label"] != after[0]["label"]
        elif action == "Set bounds and label":
            material_changes += any(
                before[0][field] != after[0][field]
                for field in ("start", "end", "label")
            )
        elif action == "annotate_clip":
            material_changes += before["transcript"] != after[
                "transcript"
            ] or effective(before["snr"]) != effective(after["snr"])
        elif (
            action == "boundary_rejected"
            and not (before.get("decision") or {}).get("status") == "rejected"
        ):
            material_changes += 1
    actual_minutes = latest.get("total_annotation_minutes") if latest else None
    summary = {
        **status,
        "video_id": state["id"],
        "title": source["title"],
        "dialect": source["dialect"],
        "duration_s": seconds(state["frames"]),
        **{
            f"{label}_s": seconds(
                sum(
                    r["end"] - r["start"]
                    for r in state["regions"]
                    if r["label"] == label
                )
            )
            for label in LABELS
        },
        "mean_energy_snr_db": float(np.mean(values)) if values else None,
        **{
            f"{label}_percent": (
                100
                * sum(row["transcript_status"] in outcomes for row in records)
                / voice_total
                if voice_total
                else 0
            )
            for label, outcomes in {
                "accepted_auto": {"accepted_auto"},
                "chosen_by_hand": {"accepted_manual"},
                "difficult": {"difficult", "difficult_reviewed", "untranscribable"},
                "selected_auto": {"selected_auto"},
            }.items()
        },
        "audit_entries": len(state["audit"]),
        "changes_to_decisions": material_changes,
        "annotation_minutes_total": actual_minutes,
        "annotation_minutes_per_audio_hour": actual_minutes
        / (state["frames"] / RATE / 3600)
        if actual_minutes
        else None,
        "review_minutes_per_hour_sample_estimate": latest["minutes_spent"] * 6
        if latest
        else None,
    }
    return records, summary


def export(corpus, keys, destination, settings, *, final=False):
    if not keys:
        raise ValueError("Select a recording or add a corpus source first.")
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        keys = sorted(set(keys))
        for key in keys:
            stack.enter_context(corpus.lock(key))
        states = [corpus.load(key) for key in keys]
        statuses = [validation(s, s.get("parameters") or settings) for s in states]
        for state, status in zip(states, statuses, strict=True):
            if final and (
                status["stage"] != "processed"
                or status["asr_missing"]
                or status["snr_missing"]
                or status["transcripts_missing"]
            ):
                raise ValueError(
                    f"Finish processing {state['source']['title']} before automatic export."
                )
        with TemporaryDirectory(dir=destination) as temp:
            root = Path(temp)
            records, summaries = [], []
            for state, status in zip(states, statuses, strict=True):
                rows, summary = snapshot(
                    corpus, state, root, state.get("parameters", settings), status
                )
                records.extend(rows)
                summaries.append(summary)
            csv_write(root / "master_dataset.csv", FIELDS, records)
            csv_write(root / "video_summary.csv", list(summaries[0]), summaries)
            atomic_json(
                root / "validation.json",
                {
                    "mode": "automatic" if final else "draft",
                    "transcript_policy": "Whisper first when normalized text is nonempty, otherwise MMS; empty when both are empty",
                    "course_sources_ready": len(states) >= 3
                    and len({s["source"]["dialect"].strip().casefold() for s in states})
                    >= 3
                    and all(
                        not s["source"]["preview"] and s["frames"] >= 3600 * RATE
                        for s in states
                    ),
                    "sources": summaries,
                    "report_examples_ready": sum(s["error_examples"] for s in summaries)
                    >= 5,
                },
            )
            suffix = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
            filename = (
                destination / f"corpus-{'final' if final else 'draft'}-{suffix}.zip"
            )
            partial = root / "archive.zip"
            with ZipFile(
                partial, "w", compression=ZIP_DEFLATED, compresslevel=3
            ) as archive:
                for path in sorted(root.rglob("*")):
                    if path.is_file() and path != partial:
                        archive.write(path, path.relative_to(root))
            partial.replace(filename)
    return filename
