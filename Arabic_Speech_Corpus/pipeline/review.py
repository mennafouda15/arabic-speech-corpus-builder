"""Audited annotation transactions for regions, clip timing and quality."""

from copy import deepcopy

from .core import LABELS, VOICE, audit, sample, stamp
from .segmentation import check_segments, dominant_region, new_segment, note_gaps


def find(rows, term):
    try:
        return next(row for row in rows if row.get("id", row["start"]) == term)
    except StopIteration as error:
        raise ValueError(
            "The selected row no longer exists. Refresh the recording."
        ) from error


def dataset_change(state):
    state["stage"] = "planned"
    note_gaps(state)


def region_edit(state, actor, index, operation, at, label):
    regions = state["regions"]
    if not 0 <= index < len(regions):
        raise ValueError("Select a region.")
    original = deepcopy(regions[index])
    row = regions[index]
    if operation == "Label or approve":
        if label not in LABELS:
            raise ValueError("Select a valid region label.")
        row.update(label=label, review="approved")
        affected = (row["start"], row["end"])
        result = [row]
    elif operation == "Move right edge":
        if index + 1 >= len(regions):
            raise ValueError("The final region must end at the source boundary.")
        neighbor = regions[index + 1]
        original = [original, deepcopy(neighbor)]
        if not row["start"] < at < neighbor["end"]:
            raise ValueError("The new edge must lie inside the two adjacent regions.")
        affected = (min(at, row["end"]), max(at, row["end"]))
        row.update(end=at, review="approved")
        neighbor.update(start=at, review="approved")
        result = [row, neighbor]
    elif operation == "Split region":
        if not row["start"] < at < row["end"] or label not in LABELS:
            raise ValueError(
                "Enter a timestamp within the region and a valid right-hand label."
            )
        neighbor = deepcopy(row)
        neighbor.update(start=at, label=label, review="approved")
        row.update(end=at, review="approved")
        regions.insert(index + 1, neighbor)
        affected = (at, neighbor["end"])
        result = [row, neighbor]
    else:
        raise ValueError("Select a region action.")
    revised = []
    for segment in state["segments"]:
        if segment["origin"] != "automatic" or max(
            affected[0], segment["start"]
        ) >= min(affected[1], segment["end"]):
            revised.append(segment)
            continue
        start, end = segment["start"], segment["end"]
        label, confidence = dominant_region(regions, start, end)
        eligible = all(
            region["label"] in VOICE
            for region in regions
            if max(start, region["start"]) < min(end, region["end"])
        )
        if eligible and segment["label"] == label:
            segment["region_confidence"] = confidence
            revised.append(segment)
        elif eligible:
            replacement = new_segment(start, end, label, confidence, "automatic")
            revised.append(replacement)
            audit(state, actor, "region_relabelled_clip", segment, replacement)
        else:
            audit(state, actor, "region_removed_provisional_clip", segment, None)
    state["segments"] = revised
    dataset_change(state)
    audit(state, actor, operation, original, deepcopy(result))


def approve_point(state, actor, point, status, note):
    if status not in ("approved", "rejected"):
        raise ValueError("Select approve or reject.")
    if not 0 <= point <= state["frames"]:
        raise ValueError("Cut is outside the recording.")
    key = str(point)
    before = state["boundary_reviews"].get(key)
    row = {"status": status, "note": note.strip(), "actor": actor, "time_utc": stamp()}
    state["boundary_reviews"][key] = row
    audit(
        state, actor, f"boundary_{status}", {"sample": point, "decision": before}, row
    )


def edit_boundary(state, actor, old, new, note, settings):
    if old == new:
        approve_point(state, actor, old, "approved", note)
        return
    before = [row for row in state["segments"] if old in (row["start"], row["end"])]
    if not before:
        raise ValueError("Select one of the current segment edges to move.")
    updated = []
    for row in before:
        a = new if row["start"] == old else row["start"]
        b = new if row["end"] == old else row["end"]
        _, confidence = dominant_region(state["regions"], a, b)
        updated.append(new_segment(a, b, row["label"], confidence, "manual"))
    replace_segments(state, actor, before, updated, "move_boundary", settings)
    approve_point(state, actor, old, "rejected", f"Moved to sample {new}. {note}")
    approve_point(state, actor, new, "approved", note)


def replace_segments(state, actor, before, updated, action, settings):
    removed = {row["id"] for row in before}
    rows = [row for row in state["segments"] if row["id"] not in removed] + updated
    check_segments(rows, state["frames"], settings)
    state["segments"] = sorted(rows, key=lambda row: row["start"])
    dataset_change(state)
    audit(state, actor, action, deepcopy(before), deepcopy(updated))


def clip_edit(state, actor, key, operation, a, b, label, settings):
    if label not in LABELS:
        raise ValueError("Select a valid clip label.")
    current = [] if operation == "Add" else [find(state["segments"], key)]
    if operation == "Delete":
        intervals = []
    elif operation in ("Add", "Set bounds and label"):
        intervals = [(a, b, label)]
    elif operation == "Split at start field":
        source = current[0]
        intervals = [(source["start"], a, source["label"]), (a, source["end"], label)]
    elif operation == "Merge with next":
        source = current[0]
        index = state["segments"].index(source)
        if index + 1 == len(state["segments"]):
            raise ValueError("There is no following clip.")
        following = state["segments"][index + 1]
        current.append(following)
        intervals = [(source["start"], following["end"], label)]
    else:
        raise ValueError("Select a clip action.")
    updated = [
        new_segment(
            start, end, kind, dominant_region(state["regions"], start, end)[1], "manual"
        )
        for start, end, kind in intervals
    ]
    if len(current) == len(updated) == 1:
        previous, replacement = current[0], updated[0]
        if (previous["id"], previous["label"]) == (
            replacement["id"],
            replacement["label"],
        ):
            updated = [deepcopy(previous)]
            updated[0]["origin"] = "manual"
    replace_segments(state, actor, current, updated, operation, settings)


def annotate_clip(state, actor, key, transcript_action, text, quality_action):
    row = find(state["segments"], key)
    before = deepcopy(row)
    if transcript_action != "Keep":
        if row["label"] not in VOICE:
            raise ValueError("Only speech and mixed clips use transcriptions.")
        if transcript_action in ("Use Whisper", "Use MMS"):
            text = row["asr"].get(
                "whisper" if transcript_action == "Use Whisper" else "mms", ""
            )
        if transcript_action != "Mark difficult" and not text.strip():
            raise ValueError("A transcript is required for acceptance.")
        row.update(
            transcript=text.strip(),
            transcript_status="difficult_reviewed"
            if transcript_action == "Mark difficult"
            else "accepted_manual",
        )
    if quality_action != "Keep":
        if row["snr"] is None:
            raise ValueError("Run analysis before reviewing SNR.")
        if quality_action == "Confirm automatic":
            if row["snr"]["automatic"] not in ("clean", "noisy"):
                raise ValueError("Choose clean or noisy based on listening.")
            row["snr"].pop("override", None)
        else:
            row["snr"]["override"] = quality_action
        row["snr"]["review"] = "approved"
    if before != row:
        row["origin"] = "manual"
        audit(state, actor, "annotate_clip", before, deepcopy(row))


def resolve_gap(state, actor, start, note):
    if not note.strip():
        raise ValueError("Record what was checked and why the interval is excluded.")
    row = find(state["gaps"], start)
    before = row.copy()
    row.update(status="reviewed_exclusion", note=note.strip())
    audit(state, actor, "exclude_gap", before, row.copy())


def evaluate(
    state, actor, start, reviewed_minutes, values, errors, annotation_minutes=None
):
    if not 0 <= start or start + sample(600) > state["frames"]:
        raise ValueError("Select a full ten-minute interval inside the source.")
    if not 0 < reviewed_minutes <= 1440:
        raise ValueError("Enter elapsed annotator minutes.")
    if annotation_minutes is not None and not 0 < annotation_minutes <= 100000:
        raise ValueError("Enter total annotation minutes or leave that field blank.")
    counts = []
    for value in values:
        if value is None or int(value) != value or value < 0:
            raise ValueError("Enter nonnegative whole-number counts.")
        counts.append(int(value))
    for total, wrong in zip(counts[::2], counts[1::2], strict=True):
        if wrong > total:
            raise ValueError("Errors cannot exceed the number checked.")
    entries = []
    for line in errors.splitlines():
        if line.strip():
            at, separator, reason = line.partition("|")
            if not separator or not reason.strip():
                raise ValueError(
                    "Each error example needs timestamp in seconds | reason."
                )
            position = sample(at.strip())
            if not start <= position < start + sample(600):
                raise ValueError("An error example is outside the evaluation interval.")
            entries.append({"sample": position, "reason": reason.strip()})
    record = {
        "start": start,
        "end": start + sample(600),
        "minutes_spent": reviewed_minutes,
        "total_annotation_minutes": annotation_minutes,
        "regions_checked": counts[0],
        "wrong_region_labels": counts[1],
        "cuts_checked": counts[2],
        "word_splits": counts[3],
        "accepted_checked": counts[4],
        "accepted_text_errors": counts[5],
        "errors": entries,
        "actor": actor,
        "time_utc": stamp(),
    }
    state["evaluations"].append(record)
    audit(state, actor, "manual_evaluation", None, record)
