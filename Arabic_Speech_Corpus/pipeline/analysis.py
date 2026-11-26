"""Streaming frame features and four-class region proposals."""

import logging
import shutil
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import soundfile as sf
from filelock import FileLock
from scipy.signal import resample_poly

from .core import FRAME, RATE, sample

LOG = logging.getLogger(__name__)


def streaming_features(path, predict, block_frames=1000):
    """Keep the supplied recurrent predictor alive across all disk reads."""
    with sf.SoundFile(path) as source:
        results = np.empty(((source.frames + FRAME - 1) // FRAME, 2), dtype=np.float32)
        index = 0
        for block in source.blocks(blocksize=block_frames * FRAME, dtype="float32"):
            for offset in range(0, len(block), FRAME):
                signal = block[offset : offset + FRAME]
                energy = np.mean(np.square(signal, dtype=np.float64))
                padded = (
                    np.pad(signal, (0, FRAME - len(signal)))
                    if len(signal) < FRAME
                    else signal
                )
                results[index] = (predict(padded), 10 * np.log10(max(energy, 1e-12)))
                index += 1
    return results


def silero_features(path, threads):
    import torch
    from silero_vad import load_silero_vad

    torch.set_num_threads(threads)
    model = load_silero_vad(onnx=False)
    model.reset_states()
    with torch.inference_mode():
        return streaming_features(
            path, lambda frame: model(torch.from_numpy(frame), RATE).item()
        )


def windows(path, width, step, batch_size):
    with sf.SoundFile(path) as source:
        batch = []
        for start in range(0, source.frames, step):
            source.seek(start)
            signal = source.read(width, dtype="float32")
            resampled = resample_poly(signal, 2, 1)
            batch.append(
                (
                    start,
                    start + len(signal),
                    np.pad(resampled, (0, 2 * width - len(resampled))),
                )
            )
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch


def frame_slice(features, start, end):
    return features[start // FRAME : (end + FRAME - 1) // FRAME]


def panns_checkpoint():
    """Install the upstream artifacts without requiring wget on Windows."""
    directory = Path.home() / "panns_data"
    directory.mkdir(parents=True, exist_ok=True)
    files = (
        (
            "class_labels_indices.csv",
            "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv",
            None,
        ),
        (
            "Cnn14_mAP=0.431.pth",
            "https://zenodo.org/records/3987831/files/Cnn14_mAP%3D0.431.pth",
            327428481,
        ),
    )
    with FileLock(str(directory / ".corpus-download.lock"), timeout=300):
        for filename, url, expected in files:
            target = directory / filename
            if target.exists() and (
                target.stat().st_size == expected
                if expected
                else len(target.read_text(encoding="utf-8").splitlines()) == 528
            ):
                continue
            partial = target.with_suffix(".downloading")
            LOG.info("Downloading PANNs artifact %s", filename)
            try:
                with urlopen(url, timeout=90) as response, partial.open("wb") as output:
                    shutil.copyfileobj(response, output)
                valid = (
                    partial.stat().st_size == expected
                    if expected
                    else len(partial.read_text(encoding="utf-8").splitlines()) == 528
                )
                if not valid:
                    raise RuntimeError(f"Incomplete PANNs artifact: {filename}")
                partial.replace(target)
            finally:
                partial.unlink(missing_ok=True)
    return directory / files[-1][0]


def panns_scores(path, settings):
    import torch

    checkpoint = panns_checkpoint()
    from panns_inference import AudioTagging, labels

    if settings["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was selected but PyTorch cannot access a CUDA device.")
    torch.set_num_threads(settings["threads"])
    model = AudioTagging(checkpoint_path=str(checkpoint), device=settings["device"])
    speech, music = list(labels).index("Speech"), list(labels).index("Music")
    width = sample(settings["region_window_seconds"])
    step = sample(settings["region_step_seconds"])
    for index, batch in enumerate(windows(path, width, step, settings["batch_size"])):
        predictions, _ = model.inference(np.stack([wave for _, _, wave in batch]))
        if index % 25 == 0:
            LOG.info("PANNs classified %.1f minutes", batch[-1][1] / RATE / 60)
        for (start, end, _), row in zip(batch, predictions, strict=True):
            yield start, end, float(row[speech]), float(row[music])


def classify_regions(scores, features, frames, settings):
    """Vote on overlapping AudioSet windows and fuse frame-level speech and energy."""
    step = sample(settings["region_step_seconds"])
    bins = (frames + step - 1) // step
    totals = np.zeros((bins, 3), dtype=np.float64)
    for start, end, speech, music in scores:
        if not np.isfinite([speech, music]).all():
            raise RuntimeError("PANNs returned a non-finite score.")
        for cell in range(start // step, (end + step - 1) // step):
            cell_start, cell_end = cell * step, min((cell + 1) * step, frames)
            weight = min(end, cell_end) - max(start, cell_start)
            totals[cell] += np.array([speech, music, 1]) * weight

    regions = []
    for cell, (speech_total, music_total, weight) in enumerate(totals):
        start, end = cell * step, min((cell + 1) * step, frames)
        observations = frame_slice(features, start, end)
        active = np.mean(observations[:, 1] > settings["silence_dbfs"])
        voiced = np.mean(observations[:, 0] >= settings["vad_speech"])
        speech = float(speech_total / max(weight, 1))
        music = float(music_total / max(weight, 1))
        speech_threshold = settings["speech_score"]
        music_threshold = settings["music_score"]
        speech_axis = (
            max(speech - speech_threshold, (voiced - 0.15) * 0.85)
            if voiced >= 0.04
            else min(-0.01, speech - speech_threshold)
        )
        music_axis = music - music_threshold
        if active <= 0.08 and voiced < 0.04:
            label = "silence"
            confidence = float(np.clip(1 - active * 3 - voiced * 3, 0, 1))
        else:
            label = {
                (True, True): "mixed",
                (True, False): "speech",
                (False, True): "music",
                (False, False): "silence",
            }[(speech_axis >= 0, music_axis >= 0)]
            confidence = float(
                np.clip(0.5 + min(abs(speech_axis), abs(music_axis)), 0, 1)
            )
            if label == "silence":
                confidence = min(confidence, 0.50)
        uncertain = confidence < settings["region_review_below"]
        item = {
            "start": start,
            "end": end,
            "label": label,
            "confidence": confidence,
            "review": "pending" if uncertain else "automatic",
            "evidence": {
                "speech_tag": speech,
                "music_tag": music,
                "vad_fraction": float(voiced),
                "active_fraction": float(active),
            },
        }
        if regions and (regions[-1]["label"], regions[-1]["review"]) == (
            label,
            item["review"],
        ):
            previous = regions[-1]
            previous_length = previous["end"] - previous["start"]
            length = end - start
            for field in previous["evidence"]:
                previous["evidence"][field] = (
                    previous["evidence"][field] * previous_length
                    + item["evidence"][field] * length
                ) / (previous_length + length)
            previous["confidence"] = min(previous["confidence"], confidence)
            previous["end"] = end
        else:
            regions.append(item)
    return regions


def save_features(path, values):
    temp = Path(path).with_suffix(".partial.npy")
    np.save(temp, values, allow_pickle=False)
    temp.replace(path)
