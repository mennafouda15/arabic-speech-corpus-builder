"""Pause detection, duration-constrained planning and timing validation."""

from bisect import bisect_left, bisect_right
from itertools import groupby

import numpy as np

from .core import FRAME, RATE, VOICE, identifier, sample


def quiet_frames(features, settings):
    # The relative gate prevents low VAD confidence alone from creating a pause.
    energy = features[:, 1]
    floor = float(np.percentile(energy, 20))
    gate = min(-27, max(settings["silence_dbfs"], floor + 9))
    return (features[:, 0] <= settings["vad_pause"]) & (energy <= gate)


def detect_pauses(features, frames, settings):
    flags = quiet_frames(features, settings)
    edges = np.flatnonzero(np.diff(np.r_[False, flags, False]))
    minimum = sample(settings["minimum_padding_seconds"])
    pauses = []
    for start, end in edges.reshape(-1, 2):
        a, b = int(start) * FRAME, min(int(end) * FRAME, frames)
        if b - a < minimum:
            continue
        pauses.append(
            {
                "start": a,
                "end": b,
                "center": (a + b) // 2,
                "mean_vad": float(np.mean(features[start:end, 0])),
                "mean_dbfs": float(np.mean(features[start:end, 1])),
                "two_sided_padding": b - a >= 2 * minimum,
            }
        )
    return pauses


def review_status(state, position):
    return state["boundary_reviews"].get(str(position), {}).get("status", "proposed")


def new_segment(start, end, label, region_confidence, origin):
    return {
        "id": identifier(start, end),
        "start": start,
        "end": end,
        "label": label,
        "region_confidence": region_confidence,
        "origin": origin,
        "snr": None,
        "asr": {},
        "transcript": "",
        "transcript_status": "pending" if label in VOICE else "not_applicable",
    }


def dominant_region(regions, start, end):
    weights = {}
    evidence = []
    for region in regions:
        overlap = min(end, region["end"]) - max(start, region["start"])
        if overlap > 0:
            weights[region["label"]] = weights.get(region["label"], 0) + overlap
            evidence.append((overlap, region["confidence"]))
    label = max(weights, key=weights.get) if weights else "speech"
    if "mixed" in weights and "speech" in weights:
        label = "mixed"
    confidence = min(
        (confidence for _, confidence in evidence if confidence is not None),
        default=None,
    )
    return label, confidence


def optimal_intervals(nodes, low, high, target, edge_penalties):
    """Find a maximum-coverage chain, allowing uncovered intervals to be reported."""
    values = [0.0] * len(nodes)
    parents = [None] * len(nodes)
    for right, end in enumerate(nodes):
        if right:
            values[right] = values[right - 1]
        first = bisect_left(nodes, end - high, 0, right)
        last = bisect_right(nodes, end - low, first, right)
        for left in range(first, last):
            length = end - nodes[left]
            score = (
                values[left]
                + length
                - 0.13 * abs(length - target)
                - edge_penalties[left][0]
                - edge_penalties[right][1]
            )
            if score > values[right]:
                values[right], parents[right] = score, left
    selected = []
    right = len(nodes) - 1
    while right > 0:
        left = parents[right]
        if left is None:
            right -= 1
        else:
            selected.append((nodes[left], nodes[right]))
            right = left
    return list(reversed(selected))


def note_gaps(state):
    existing = {(row["start"], row["end"]): row for row in state["gaps"]}
    gaps = []
    for voiced, groups in groupby(
        state["regions"], key=lambda row: row["label"] in VOICE
    ):
        regions = list(groups)
        if not voiced:
            continue
        cursor, finish = regions[0]["start"], regions[-1]["end"]
        for piece in [*state["segments"], {"start": finish, "end": finish}]:
            if piece["end"] <= cursor and piece["start"] != finish:
                continue
            limit = min(piece["start"], finish)
            if limit > cursor:
                gaps.append(
                    existing.get(
                        (cursor, limit),
                        {
                            "start": cursor,
                            "end": limit,
                            "reason": "Uncovered speech/mixed interval",
                            "status": "pending",
                        },
                    )
                )
            cursor = max(cursor, min(piece["end"], finish))
            if cursor >= finish:
                break
    state["gaps"] = gaps


def plan(state, settings):
    low = sample(settings["minimum_clip_seconds"])
    high = sample(settings["maximum_clip_seconds"])
    target = sample(settings["target_clip_seconds"])
    padding = sample(settings["padding_seconds"])

    def padding_cost(available):
        if available < padding:
            return 2 * (padding - available)
        return min(RATE, 0.8 * max(0, available - sample(0.20)))

    pause_centers = [row["center"] for row in state["pauses"]]
    existing = {row["id"]: row for row in state["segments"]}
    reviewed_positions = {
        int(key)
        for key, row in state["boundary_reviews"].items()
        if row["status"] == "approved"
    }
    proposed = []
    for voiced, groups in groupby(
        state["regions"], key=lambda row: row["label"] in VOICE
    ):
        regions = list(groups)
        if not voiced:
            continue
        start, end = regions[0]["start"], regions[-1]["end"]
        pauses = state["pauses"][
            bisect_left(pause_centers, start) : bisect_right(pause_centers, end)
        ]
        nodes = {}
        for pause in pauses:
            a, b = max(start, pause["start"]), min(end, pause["end"])
            near_start = min(b, a + padding)
            near_end = max(a, b - padding)
            positions = (
                {pause["center"]}
                if b - a < 2 * padding
                else {near_start, near_end, pause["center"]}
            )
            for point in positions:
                if start <= point <= end and review_status(state, point) != "rejected":
                    nodes[point] = (padding_cost(b - point), padding_cost(point - a))
        # Region edges can be auditioned, but are kept pending and penalized.
        for point in (start, end):
            if review_status(state, point) != "rejected":
                nodes.setdefault(point, (RATE, RATE))
        for point in reviewed_positions:
            if start <= point <= end:
                nodes[point] = (0, 0)
        ordered = sorted(nodes)
        for a, b in optimal_intervals(
            ordered, low, high, target, [nodes[n] for n in ordered]
        ):
            label, confidence = dominant_region(regions, a, b)
            row = new_segment(a, b, label, confidence, "automatic")
            prior = existing.get(row["id"])
            if prior and prior["label"] == label:
                row = prior
            proposed.append(row)
    state["segments"] = proposed
    note_gaps(state)


def check_segments(rows, frames, settings):
    low, high = (
        sample(settings["minimum_clip_seconds"]),
        sample(settings["maximum_clip_seconds"]),
    )
    prior_end = 0
    for row in sorted(rows, key=lambda item: (item["start"], item["end"])):
        a, b = row["start"], row["end"]
        if not 0 <= a < b <= frames or not low <= b - a <= high:
            raise ValueError(
                "Each clip must stay inside the recording and last 5–15 seconds."
            )
        if a < prior_end:
            raise ValueError(
                "Clips overlap. Adjust, split, or merge the adjacent clips."
            )
        prior_end = b


def padding_measurement(gated, start, end):
    first, last = start // FRAME, (end - 1) // FRAME
    left = first
    while left <= last and gated[left]:
        left += 1
    right = last
    while right >= first and gated[right]:
        right -= 1
    return {
        "left_s": max(0, min(end, left * FRAME) - start) / RATE,
        "right_s": max(0, end - max(start, (right + 1) * FRAME)) / RATE,
    }
