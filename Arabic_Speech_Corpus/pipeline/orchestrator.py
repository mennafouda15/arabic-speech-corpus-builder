"""Resumable processing. Source audio and completed stages survive interruptions."""

import gc
import logging

import numpy as np

from .analysis import (
    classify_regions,
    frame_slice,
    panns_scores,
    save_features,
    silero_features,
)
from .core import VOICE, audio_slice
from .quality import MMS, Whisper, agreement, quality
from .segmentation import detect_pauses, plan

LOG = logging.getLogger(__name__)


def features_for(corpus, key):
    return np.load(
        corpus.directory(key) / "frames.npy", mmap_mode="r", allow_pickle=False
    )


def effective(snr):
    return (snr or {}).get("override", (snr or {}).get("automatic", "pending"))


def run(corpus, key, settings, progress=lambda *_: None):
    with corpus.lock(key):
        state = corpus.load(key)
        if not state["frames"]:
            raise ValueError("Download and extract the audio first.")
        directory = corpus.directory(key)
        wave_path = directory / "audio.wav"
        execution = {name: settings[name] for name in ("batch_size", "threads")}
        if "parameters" not in state:
            state["parameters"] = settings.copy()
            corpus.save(state)
        elif settings != state["parameters"]:
            LOG.warning(
                "Resuming %s with saved model/analysis settings and current thread/batch limits",
                key,
            )
        settings = {**state["parameters"], **execution}
        state["execution"] = execution
        features_path = directory / "frames.npy"
        if not features_path.exists():
            progress(0.05, "Silero VAD and RMS")
            save_features(
                features_path, silero_features(wave_path, settings["threads"])
            )
        features = features_for(corpus, key)
        if not state["regions"]:
            progress(0.17, "PANNs audio tagging")
            scores = panns_scores(wave_path, settings)
            state["regions"] = classify_regions(
                scores, features, state["frames"], settings
            )
            gc.collect()
            state["stage"] = "regions"
            corpus.save(state)
        if state["stage"] == "regions":
            progress(0.40, "Natural-pause candidates")
            state["pauses"] = detect_pauses(features, state["frames"], settings)
            plan(state, settings)
            state["stage"] = "planned"
            corpus.save(state)
        if "models" not in state:
            state["models"] = {
                "tags": "PANNs Cnn14_mAP=0.431, AudioSet, 32 kHz",
                "vad": "Silero VAD packaged JIT, 16 kHz",
                "whisper": settings["whisper_model"],
                "mms": settings["mms_model"],
                "mms_adapter": settings["mms_language"],
            }
        rows = state["segments"]
        size = settings["batch_size"]
        missing = [row for row in rows if row["snr"] is None]
        for start in range(0, len(missing), size):
            progress(0.43 + 0.12 * start / len(missing), "Dual SNR estimation")
            for row in missing[start : start + size]:
                a, b = row["start"], row["end"]
                row["snr"] = quality(
                    audio_slice(wave_path, a, b),
                    frame_slice(features, a, b),
                    row["label"],
                    settings,
                )
            corpus.save(state)
        for slot, engine, begin in (("whisper", Whisper, 0.56), ("mms", MMS, 0.76)):
            missing = [
                row for row in rows if row["label"] in VOICE and slot not in row["asr"]
            ]
            if not missing:
                continue
            progress(begin, f"Loading {slot}")
            evaluator = engine(settings)
            try:
                for start in range(0, len(missing), size):
                    batch = missing[start : start + size]
                    progress(
                        begin + 0.19 * start / len(missing),
                        f"{slot}: {start}/{len(missing)} clips",
                    )
                    waves = [
                        audio_slice(wave_path, row["start"], row["end"])
                        for row in batch
                    ]
                    for row, prediction in zip(
                        batch, evaluator.predict(waves), strict=True
                    ):
                        row["asr"][slot] = prediction
                    corpus.save(state)
            finally:
                del evaluator
                gc.collect()
        for row in rows:
            asr = row["asr"]
            if row["label"] in VOICE and "comparison" not in asr:
                result = agreement(asr["whisper"], asr["mms"], settings)
                asr["comparison"] = result
                if row["transcript_status"] == "pending":
                    row["transcript_status"] = result["outcome"]
                    if result["outcome"] == "accepted_auto":
                        row["transcript"] = asr["whisper"]
        state["stage"] = "processed"
        corpus.save(state)
        progress(1.0, "Processing complete")
    return state
