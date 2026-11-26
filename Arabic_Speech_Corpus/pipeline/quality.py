"""Independent SNR estimators and Arabic ASR agreement."""

import unicodedata
from functools import lru_cache

import numpy as np

from .core import VOICE

ARABIC_MAP = str.maketrans("أإآٱةى", "ااااهي")


def normalize(text):
    clean = []
    for char in unicodedata.normalize("NFKC", text).translate(ARABIC_MAP):
        category = unicodedata.category(char)
        if char == "ـ" or category.startswith("M") or category == "Cf":
            continue
        clean.append(" " if category.startswith(("P", "S")) else char)
    return " ".join("".join(clean).split())


def agreement(raw_a, raw_b, settings):
    from jiwer import process_characters, process_words

    a, b = normalize(raw_a), normalize(raw_b)
    words = process_words(a, b)
    chars = process_characters(a.replace(" ", ""), b.replace(" ", ""))
    edit_count = words.substitutions + words.deletions + words.insertions
    if not a or not b:
        outcome = "difficult"
    elif chars.cer <= settings["agreement_cer"]:
        outcome = "accepted_auto"
    elif edit_count <= settings["minor_word_edits"]:
        outcome = "needs_choice"
    else:
        outcome = "difficult"
    return {
        "whisper_normalized": a,
        "mms_normalized": b,
        "wer_whisper_reference": words.wer,
        "cer_whisper_reference": chars.cer,
        "word_edits": edit_count,
        "outcome": outcome,
    }


def energy_snr(feature_rows, settings):
    power = np.power(10.0, feature_rows[:, 1].astype(np.float64) / 10)
    voiced = power[feature_rows[:, 0] >= settings["vad_speech"]]
    pauses = power[feature_rows[:, 0] <= settings["vad_pause"]]
    if len(voiced) < 4 or len(pauses) < 4:
        return None, "insufficient voiced or pause frames"
    observed = float(voiced.mean())
    noise = float(np.median(pauses))
    if noise <= 1.05e-12:
        return None, "noise floor is zero or below measurable resolution"
    if observed <= noise:
        return None, "speech-plus-noise power does not exceed pause power"
    return float(10 * np.log10((observed - noise) / noise)), "ok"


@lru_cache(maxsize=1)
def wada_curve():
    # Kim & Stern (2008), alpha=0.4. See docs/METHODS.md for numerical integration.
    from scipy.special import gammaincinv, ndtri
    from scipy.stats import qmc

    points = qmc.Sobol(d=2, scramble=True, seed=2008).random_base2(19)
    speech = gammaincinv(0.4, points[:, 0]) / np.sqrt(0.4 * 1.4)
    noise = ndtri(points[:, 1])
    db = np.arange(-20.0, 61.0)
    statistic = []
    for snr in db:
        amplitude = np.maximum(np.abs(speech + noise * 10 ** (-snr / 20)), 1e-10)
        statistic.append(np.log(np.mean(amplitude)) - np.mean(np.log(amplitude)))
    monotone = np.maximum.accumulate(statistic)
    unique, indices = np.unique(monotone, return_index=True)
    return db[indices], unique


def wada_snr(wave):
    x = np.asarray(wave, dtype=np.float64)
    x = x - np.mean(x) if x.size else x
    if x.size < 512 or np.mean(x * x) < 1e-12:
        return None, "insufficient audio energy"
    amplitude = np.abs(x)
    usable = amplitude > 1e-10
    if np.mean(usable) < 0.90:
        return None, "too many zero-amplitude samples"
    amplitude = amplitude[usable]
    statistic = float(np.log(np.mean(amplitude)) - np.mean(np.log(amplitude)))
    db, curve = wada_curve()
    if not curve[0] <= statistic <= curve[-1]:
        return None, "statistic outside WADA model range"
    return float(np.interp(statistic, curve, db)), "ok"


def quality(wave, feature_rows, label, settings):
    if label not in VOICE:
        return {
            "energy_db": None,
            "energy_status": "not_applicable",
            "wada_db": None,
            "wada_status": "not_applicable",
            "automatic": "not_applicable",
            "review": "automatic",
        }
    energy, energy_note = energy_snr(feature_rows, settings)
    wada, wada_note = wada_snr(wave)
    estimates = [estimate for estimate in (energy, wada) if estimate is not None]
    threshold = settings["snr_threshold_db"]
    automatic = (
        ("clean" if min(estimates) >= threshold else "noisy")
        if estimates
        else "unknown"
    )
    pending = (
        len(estimates) < 2
        or max(estimates) - min(estimates) >= settings["snr_disagreement_db"]
        or min(estimates) < threshold <= max(estimates)
    )
    return {
        "energy_db": energy,
        "energy_status": energy_note,
        "wada_db": wada,
        "wada_status": wada_note,
        "automatic": automatic,
        "review": "pending" if pending else "automatic",
        "threshold_db": threshold,
    }


class Whisper:
    def __init__(self, settings):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(
            settings["whisper_model"],
            device=settings["device"],
            compute_type=settings["whisper_compute"],
            cpu_threads=settings["threads"],
        )

    def predict(self, waves):
        predictions = []
        for wave in waves:
            segments, _ = self.model.transcribe(
                wave,
                language="ar",
                task="transcribe",
                beam_size=5,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            predictions.append(" ".join(part.text.strip() for part in segments).strip())
        return predictions


class MMS:
    def __init__(self, settings):
        import torch
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.torch = torch
        self.device = settings["device"]
        model_id, language = settings["mms_model"], settings["mms_language"]
        torch.set_num_threads(settings["threads"])
        self.processor = AutoProcessor.from_pretrained(model_id, target_lang=language)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            model_id, target_lang=language, ignore_mismatched_sizes=True
        )
        self.model.to(self.device).eval()

    def predict(self, waves):
        lengths = self.torch.tensor([len(wave) for wave in waves])
        inputs = self.processor(
            list(waves),
            sampling_rate=16_000,
            return_tensors="pt",
            padding=True,
            return_attention_mask=True,
        )
        with self.torch.inference_mode():
            logits = self.model(**inputs.to(self.device)).logits
            ids = logits.argmax(dim=-1).cpu()
            sizes = self.model._get_feat_extract_output_lengths(lengths)
        return self.processor.batch_decode(
            [row[: int(size)] for row, size in zip(ids, sizes, strict=True)]
        )
