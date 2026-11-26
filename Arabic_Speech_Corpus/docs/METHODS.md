# Methods and model provenance

## Source and indexing

yt-dlp returns website metadata and downloads the selected single video. Its upstream license is the Unlicense. FFmpeg converts the first audio track to a mono 16 kHz WAV with signed little-endian 16-bit PCM. Format and duration are checked after extraction. All interval bounds are integer samples with an inclusive start and exclusive end. Provenance stores both the submitted and canonical URLs, provider ID, title, creator, date, provider duration, extracted duration, dialect, reported license and permission notes. A missing license is recorded as null. The local source key hashes the provider name and video ID to identify URL aliases.

## Region labels

[PANNs paper](https://arxiv.org/abs/1912.10211), [inference package](https://github.com/qiuqiangkong/panns_inference), [Cnn14 checkpoint](https://zenodo.org/records/3987831), and [AudioSet class index](https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/class_labels_indices.csv).

The PANNs inference code uses MIT. The Zenodo checkpoint record lists CC BY 4.0. The app downloads the 327,428,481-byte Cnn14 AudioSet checkpoint and 527-label AudioSet index into the current user's `panns_data` directory. No external wget command is required. The audio is upsampled to 32 kHz for Cnn14 without recovering content above the source Nyquist frequency. The model scores four-second windows with a two-second stride; every two-second output cell receives overlap-weighted Speech and Music scores. Speech requires some supporting Silero activity; strong activity can supply additional speech evidence. Music is treated as an independent axis. Their concurrence produces mixed. Low activity and low energy indicate silence. Active cells with neither tag are provisionally assigned to silence and flagged for review. Aggregation can blur rapid alternations between speech and music. Use the spectrogram and audio player to separate alternation from simultaneous sound. Neighboring cells with the same label and review status merge; the conservative minimum confidence is retained.

The supplied confidence is a heuristic decision margin or quietness score in [0, 1]. To tune it, annotate a small separate calibration excerpt containing all four classes, compare model tags with the labels, adjust PANNs thresholds and the review margin in the config, then report error counts and sample sizes on a held-out 10-minute interval of each source. Exact calibration would require more independently labelled audio. No Arabic-region accuracy number is assumed by this implementation.

## Acoustic cuts

[Silero VAD](https://github.com/snakers4/silero-vad) supplies its packaged MIT-licensed TorchScript model. Each recording uses one recurrent stream of 512-sample frames. Disk reads are chunked and the state is reset only for a new recording. Each frame has a speech probability and RMS level in dBFS. Candidate pauses require both low probability and low energy relative to the source's background floor. The candidate set samples long pauses near the desired 150 ms pad as well as at the midpoint. The planner searches legal 5–15 s intervals between candidate positions, preferring broad coverage, a 10 s target and stronger padding. Region borders are penalized provisional endpoints; their position may be governed by the classification window. If a feasible interval is absent, the gap appears for inspection. Padding is estimated from contiguous gated frames directly before or after each edge and is resolution-limited to 32 ms. Acoustic pause, word boundary and manual approval are distinct observations. Report voiced coverage, real word splits, and measured versus desired edge padding.

## SNR

The first estimator uses mean speech-frame power and median low-VAD pause-frame power. The estimated SNR is 10 log10((speech-plus-noise power minus noise power) / noise power). It is undefined if fewer than four usable frames exist in either class, if pause power is unavailable, or if subtraction would be nonpositive.

The second estimator implements [Kim and Stern's WADA-SNR](https://www.isca-archive.org/interspeech_2008/kim08e_interspeech.html). It removes the DC mean and computes log(E|x|) minus E(log|x|). A deterministic, scrambled Sobol integral builds the lookup curve for an additive Gaussian noise model and a symmetric gamma-amplitude speech model (shape 0.4). Because the additive Gaussian is symmetric, sampling the positive half of the speech model gives the same observed absolute-amplitude distribution as a random speech sign. Variances set the SNR swept from −20 to 60 dB. The code interpolates in the tabulated statistic and flags insufficient audio, excessive zeros, or an out-of-range statistic. Music, nonstationary noise, hard clipping and overlapping speakers can break its assumptions.

The conservative default is clean when available estimates all meet the configurable 20 dB threshold, and noisy when any estimate is below it. Flag a missing estimate, threshold disagreement or large numerical disagreement for listening. Use an audibility-based check on the selected dialects to justify retaining or tuning 20 dB. Background music is part of the measured interferer for mixed clips. Energy and WADA values have separate diagnostics.

## Arabic ASR and agreement

[Whisper large-v3, CTranslate2 checkpoint](https://huggingface.co/Systran/faster-whisper-large-v3) and [Faster-Whisper upstream](https://github.com/SYSTRAN/faster-whisper) use the MIT license. The CPU configuration runs INT8 and explicitly requests Arabic transcription with beam size five and no cross-clip conditioning. Each clip is decoded independently.

[Meta MMS 1B All](https://huggingface.co/facebook/mms-1b-all) is distributed under CC BY-NC 4.0. The app uses its `ara` adapter and vocabulary with Transformers. It batches 16 kHz waveforms with attention masks, removes padded logit frames, and decodes with CTC. The common Arabic adapter can perform differently across dialects. Both engines obtain checkpoints using the Hugging Face cache. File downloads can take several GB. Settings record the model identifiers; for exact experimental reproducibility record the resolved checkpoint revisions and package versions in the report.

Keep raw text, normalize with Unicode NFKC, remove diacritics, tatweel and punctuation, map alef forms to alef, ta marbuta to ha and alef maqsura to ya. jiwer computes word edits, WER using Whisper as comparison reference, and CER on normalized characters excluding spaces. Nonempty predictions with CER ≤ 2% are automatically accepted, ≤ 3 word edits require an annotator choice, and larger differences or empty normalized transcripts are difficult. Agreement can occur when both outputs contain the same error. To measure recognition quality against human truth, compare either output or the accepted transcript with a human reference.

## Test data and corpus measurements

Synthetic audio and stubbed model responses are used only in automated tests for known conditions, including resume and expected agreement. The application always calls the pretrained integrations. Course deliverables use three actual licensed or authorized sources, the WAV/TXT corpus export, the listening logs and the final report.
