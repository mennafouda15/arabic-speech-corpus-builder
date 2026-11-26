# Arabic Speech Corpus

A local Python and Gradio workstation for downloading Arabic videos, labelling full recordings, planning speech clips and building a reviewed corpus.

## Install on Windows 11

Install Python 3.11, FFmpeg (including ffprobe), and Deno. The FFmpeg and Deno binaries must be on PATH. With Windows Package Manager:

```powershell
winget install --id Gyan.FFmpeg -e
winget install --id DenoLand.Deno -e
```

Open a new PowerShell terminal in the extracted `Arabic_Speech_Corpus` folder:

```powershell
ffmpeg -version
ffprobe -version
deno --version
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.8.0+cpu torchaudio==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Launch:

```powershell
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:7860 if the browser does not open automatically. Launch with `--port 7861` if the default port is busy. The app runs locally and requires internet for remote videos and first-time checkpoint downloads. Deno supports yt-dlp's YouTube JavaScript challenge handling. Provider restrictions, unavailable videos and licensing information vary by source. The app displays download errors and permits retrying with the same URL. Check the uploader's source and record redistribution permission before sharing audio.

For GPU use, install a matching CUDA pair of PyTorch and torchaudio in a separate environment, with NVIDIA libraries supported by your CTranslate2 build. Change `device` to `cuda` and `whisper_compute` to `float16` or `int8_float16`. See the linked upstream Faster-Whisper instructions. CPU defaults are four threads and Whisper INT8. Models run sequentially to limit peak memory. Allow several GB for each ASR checkpoint and additional disk space for source videos, WAVs and snapshots. A full three-hour run with both models can take hours on a CPU.

## Workflow

1. In **Sources**, enter your name, the URL, the Arabic dialect and permission notes. Choose video then Select **Download and extract WAV** for each. Only use **Short demo source** for demonstrations.
2. Choose a recording and select **Run or resume processing**. Each source has its own settings snapshot. The app saves the WAV, frame analysis, region timeline and plan separately, and commits completed SNR/ASR batches to disk. Resume after an interruption. An incomplete frame analysis or PANNs region pass restarts that stage. Edit `config.yaml` before starting a new recording to apply different thresholds. You can lower `batch_size` or `threads` and restart the app to apply those execution limits when resuming the same recording. Report the actual saved settings in your methods.
3. In **Regions**, enter a time and load a 2–45 s waveform/spectrogram window. The overlay marks the four classes. Select a region by timestamp, move its right edge to change the shared edge, split it, or label and approve it. Review uncertain regions. Region changes reconcile affected provisional auto clips. Previously manually edited clips remain explicit annotations. Affected coverage appears in **Cuts and gaps**.
4. In **Cuts and gaps**, select a cut and play the continuous audio across it. You can also play the before and after excerpts. Approve, reject or move and approve the cut. Moving a shared edge updates both adjoining clips. A rejected edge must be moved or removed before final export. For each uncovered interval, use the region time-window player to inspect it in parts and add valid clips, or record why the gap was excluded. The planner reports intervals it could not cover using acoustic candidates and region edges.
5. In **Clips and transcripts**, filter or search, load a clip, and listen. Use either model output or edit the right-to-left transcript. Confirm or override the quality label. Use **Mark difficult** for a reviewed unresolved transcript. You may save any intelligible partial text. **Add**, **Set bounds and label**, **Split**, **Merge**, and **Delete** support structural edits. When a clip's timing or analysis-relevant label changes, rerun the pipeline to recalculate results for that clip. Verify new cut points separately. Clips are 5–15 s and nonoverlapping.
6. In **Evaluation and export**, record a 10-minute check per source, using actual timestamps and listening. Record checked and erroneous decisions, error examples with reasons, elapsed time for the check, and total annotation minutes for the source. Use a draft export to evaluate the automatic outputs. Save at least five real, time-stamped error examples across the report.
7. Export a **Draft for selected source** or **Draft corpus** during analysis. Use **Final corpus** after processing and review. The final check enforces minimum source/dialect coverage, processed voice clips for each source, resolved review items and a 10-minute evaluation per source. The validation manifest reports readiness of the five report examples. A difficult clip can have an empty UTF-8 TXT if the annotator explicitly marked it difficult. Report how many such clips there are.

## Files and resume

`data/<source-key>/` contains the video, PCM WAV, frame features and atomic JSON state. The application reopens the same directory after restart. Use `--data PATH`, `--outputs PATH` and `--config PATH` to select a different workspace. Keep the state and source audio together. Audit records include the annotator's name, UTC timestamps and before/after values.

The dataset ZIP includes:

- A master CSV and a separate CSV per video.
- PCM16 WAV and matching UTF-8 TXT files with paths relative to each CSV.
- Source, settings and model metadata, full region timeline, acoustic pause evidence, boundary decisions, review audit, gap exceptions and evaluation records.
- Per-video duration and SNR plots, a video summary CSV and corpus validation JSON.

See [Methods and model sources](docs/METHODS.md), [Validation results](docs/VALIDATION.md), [Demo script](docs/DEMO.md) and [IEEE report source](docs/report.tex). See the [report guide](docs/REPORT_GUIDE.md) for compiling and filling it. The report source contains fields for the measurements from your three recordings and the annotators' listening checks.

Run the test suite from the project folder:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```
