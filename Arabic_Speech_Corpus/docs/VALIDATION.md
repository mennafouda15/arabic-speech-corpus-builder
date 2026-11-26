# Validation results

The reference run used Linux, Python 3.12, FFmpeg 7.1.5, Gradio 5.50, PyTorch 2.8 CPU, Silero VAD 6.2, Transformers 4.57 and Faster-Whisper 1.2.1. All Python source also parses with Python 3.11 grammar. Windows 11 installation and CUDA were outside this run.

## Automated tests

**16 passed.** The suite exercises:

| Area | Verified behavior |
| --- | --- |
| Acquisition | Provider metadata survives, under-hour corpus inputs are rejected, downloaded media is reused, and updated permission notes are audited. Download responses in this automated test come from a test provider. |
| FFmpeg | Real conversion from 48 kHz stereo to 16 kHz mono PCM16, with WAV header verification. |
| Regions | All four classes on known evidence, complete timeline, adjacent coverage and confidence bounds. |
| Long audio | Stream 3,601 seconds and a partial final frame with correct frame count and recurrent predictor continuity across read blocks. This test uses a controlled predictor to check chunking. |
| Boundaries | Pause gating, 5–15-second constraints, nonoverlapping clips, unresolved gaps, decisions preserved on reopen, sample-accurate moves and measured edge padding. |
| SNR | Energy ratio, silent and insufficient signal handling, and WADA estimates on generated gamma speech amplitudes with Gaussian noise at known 0, 10 and 20 dB. |
| ASR and resume | Arabic normalization, all three outcomes, persistent raw hypotheses and successful restart after a simulated failure before MMS. |
| Gradio | Live Gradio request/response tests for spectral plotting, playback, cut approval, editing and reopened state, and downloading a ZIP from an output folder outside the project. |
| Export | Per-video and master CSV paths, exact sample counts, UTF-8 TXT consistency, and final-source prerequisites. |
| Manual evaluation | Duration and error bounds, timestamped cases and audit logging. |

A headless Chromium launch was restricted in the test host. The Gradio checks exercised the running server and its annotation callbacks. The IEEE source was reviewed as LaTeX. Its local compile was blocked by the test host's missing LaTeX format. Compile the filled report with IEEEtran in Overleaf or a full TeX distribution.

## Pretrained integration checks

- The real Silero model produced finite 16-kHz frame observations.
- The real PANNs Cnn14 checkpoint produced Speech and Music scores on CPU.
- The actual Systran Whisper large-v3 model and MMS 1B with the Arabic adapter both loaded and decoded CPU test waveforms. Two differently sized MMS clips exercised batch padding. Whisper produced text on a silent test waveform while MMS returned an empty string, an example of why blank or differing hypotheses trigger review.
- yt-dlp retrieved the example YouTube recording's metadata and duration, 4,780 seconds. It warned about the absence of a supported JavaScript runtime in the test environment. The full video was outside the validation run.

## Short real-audio pipeline run

The pipeline processed a [63-second classical Arabic recitation](https://commons.wikimedia.org/wiki/File:Sura_Minshawi_101.ogg) by Mohamed Siddiq El-Minshawi on CPU and exported a draft dataset. The first process was terminated during Whisper inference. After restart, processing resumed from the saved acoustic plan and finished without rerunning PANNs or Silero. The two ASR models returned nonempty hypotheses for all six proposed clips. Two regions, seven cut points, one uncovered interval, six quality decisions and six transcripts remained flagged for human review. The test establishes execution and resume behavior on real audio. Dialect accuracy and annotator acceptance require the course recordings.

## Course deliverables awaiting source data

The three real hour-long sources must be selected and processed. Region accuracy by dialect, authentic word-boundary accuracy, SNR-label quality and transcript accuracy must be measured by listening. Each source needs a 10-minute manual check. Populate the report using the final export and five real, time-stamped examples. The ZIP includes application code, the test suite and an editable report source.
