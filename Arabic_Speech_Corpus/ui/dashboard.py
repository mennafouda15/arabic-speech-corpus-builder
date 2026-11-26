"""Local Gradio annotation interface."""

import logging
from pathlib import Path

import gradio as gr
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.signal import stft

from pipeline import review
from pipeline.acquisition import acquire
from pipeline.core import LABELS, RATE, audio_slice, sample, seconds
from pipeline.exporting import export, validation
from pipeline.orchestrator import effective, features_for, run
from pipeline.segmentation import padding_measurement, quiet_frames, review_status

LOG = logging.getLogger(__name__)
COLORS = {
    "speech": "#0e7490",
    "music": "#9333ea",
    "silence": "#64748b",
    "mixed": "#ea580c",
}
CSS = """
.gradio-container {max-width: 1380px !important; margin: auto !important}
.intro {background: #113449; color: #fff; padding: 20px 26px; border-radius: 14px; margin-bottom: 6px}
.intro h1 {color: #fff; margin: 0 0 4px}
.intro p {color: #dbeafe; margin: 0}
.arabic textarea {direction: rtl; text-align: right; font-size: 1.14rem; line-height: 1.8}
"""


def summary_table(corpus):
    return [
        [
            state["source"]["title"],
            state["source"]["dialect"],
            round(seconds(state["frames"]) / 60, 2),
            state["stage"],
            len(state["segments"]),
            "Demo" if state["source"]["preview"] else "Corpus",
        ]
        for state in corpus.sources()
    ]


def render_timeline(path, state, start, end):
    wave = audio_slice(path, start, end)
    stride = max(1, len(wave) // 2200)
    if wave.size >= stride:
        blocks = wave[: len(wave) // stride * stride].reshape(-1, stride)
        times = (start + np.arange(len(blocks)) * stride) / RATE
        lower, upper = blocks.min(axis=1), blocks.max(axis=1)
    else:
        times, lower, upper = [], [], []
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        row_heights=[0.30, 0.70],
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=lower,
            line={"width": 1, "color": "#1c819d"},
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=times,
            y=upper,
            fill="tonexty",
            line={"width": 1, "color": "#1c819d"},
            hoverinfo="skip",
            showlegend=False,
        ),
        row=1,
        col=1,
    )
    if wave.size >= 512:
        freq, relative, complex_amplitude = stft(wave, RATE, nperseg=512, noverlap=384)
        keep = max(1, len(relative) // 450)
        image = 20 * np.log10(np.maximum(1e-6, np.abs(complex_amplitude[:, ::keep])))
        fig.add_trace(
            go.Heatmap(
                x=relative[::keep] + seconds(start),
                y=freq,
                z=image,
                zmin=-90,
                zmax=-20,
                colorscale="Cividis",
                colorbar={"title": "dB"},
            ),
            row=2,
            col=1,
        )
    for region in state["regions"]:
        left, right = max(start, region["start"]), min(end, region["end"])
        if left < right:
            color = COLORS[region["label"]]
            for plot_row in (1, 2):
                fig.add_vrect(
                    x0=seconds(left),
                    x1=seconds(right),
                    fillcolor=color,
                    opacity=0.16,
                    line_width=1,
                    line_color=color,
                    row=plot_row,
                    col=1,
                )
            fig.add_annotation(
                x=seconds((left + right) // 2),
                y=0.94,
                yref="y domain",
                text=f"{region['label']} · {region['confidence']:.3f}",
                showarrow=False,
                font={"color": color, "size": 11},
                bgcolor="#ffffff",
                row=1,
                col=1,
            )
    fig.update_layout(
        height=430,
        margin=dict(l=54, r=25, t=18, b=44),
        template="plotly_white",
        dragmode="pan",
    )
    fig.update_yaxes(title_text="Amplitude", row=1, col=1, range=[-1, 1])
    fig.update_yaxes(title_text="Hz", row=2, col=1)
    fig.update_xaxes(title_text="Source time (s)", row=2, col=1)
    return fig


def build(corpus, settings, destination):
    destination = Path(destination)

    def choices():
        return [
            (f"{s['source']['title']}  ·  {s['source']['dialect']}", s["id"])
            for s in corpus.sources()
        ]

    def safe(function):
        def invoke(*args):
            try:
                return function(*args)
            except Exception as error:
                LOG.exception("%s failed", function.__name__)
                raise gr.Error(str(error)) from error

        return invoke

    def load_source(key):
        if not key:
            raise ValueError("Select a recording.")
        return corpus.load(key)

    def add(url, dialect, permission, preview, actor, progress=gr.Progress()):
        progress(0.08, desc="Reading link and downloading video")
        try:
            key = acquire(
                corpus,
                url.strip(),
                dialect,
                permission,
                settings,
                preview=preview,
                actor=actor,
            )
        except Exception as error:
            LOG.exception("Download/extraction failed")
            raise gr.Error(str(error)) from error
        progress(1, desc="Audio extracted")
        return (
            gr.update(choices=choices(), value=key),
            summary_table(corpus),
            "Audio ready.",
        )

    def process(key, progress=gr.Progress()):
        try:
            run(
                corpus,
                key,
                settings,
                lambda fraction, description: progress(fraction, desc=description),
            )
        except Exception as error:
            LOG.exception("Pipeline interrupted for %s", key)
            raise gr.Error(
                f"{error} Completed stages are saved. Select Run or resume to continue."
            ) from error
        return summary_table(
            corpus
        ), "Processing complete. Ready to export; corrections are optional."

    def refresh(key, query, filter_name):
        state = load_source(key)
        regions = state["regions"]
        selected = []
        for row in state["segments"]:
            snr = row["snr"]
            asr = row["asr"]
            haystack = " ".join(
                (
                    row["id"],
                    row["label"],
                    row["transcript"],
                    asr.get("whisper", ""),
                    asr.get("mms", ""),
                    str(seconds(row["start"])),
                )
            ).casefold()
            if query.casefold().strip() not in haystack:
                continue
            automatic_cuts = any(
                review_status(state, row[side]) == "automatic"
                for side in ("start", "end")
            )
            if filter_name == "Automatic cuts" and not automatic_cuts:
                continue
            if filter_name == "Uncertain SNR" and not (
                row["label"] in ("speech", "mixed")
                and (not snr or snr.get("uncertain", False))
            ):
                continue
            if filter_name == "ASR differences" and row["transcript_status"] not in (
                "selected_auto",
                "untranscribable",
            ):
                continue
            selected.append(row)
        points = sorted(
            {r[side] for r in state["segments"] for side in ("start", "end")}
        )
        point_choices = [
            (f"{seconds(p):.5f} s · {review_status(state, p)}", p) for p in points
        ]
        clip_choices = [
            (
                f"{seconds(r['start']):.3f}–{seconds(r['end']):.3f} s · {r['label']}",
                r["id"],
            )
            for r in selected
        ]
        region_choices = [
            (
                f"{seconds(r['start']):.3f}–{seconds(r['end']):.3f} s · {r['label']} · confidence {r['confidence']:.3f} · {r['review']}"
                + (" · LOW CONFIDENCE" if r.get("low_confidence", False) else ""),
                i,
            )
            for i, r in enumerate(regions)
        ]
        gap_choices = [
            (
                f"{seconds(g['start']):.3f}–{seconds(g['end']):.3f} s · {g['status']}",
                g["start"],
            )
            for g in state["gaps"]
        ]
        data = [
            [
                r["id"],
                seconds(r["start"]),
                seconds(r["end"]),
                r["label"],
                effective(r["snr"]),
                r["transcript_status"],
            ]
            for r in selected
        ]
        report = (
            validation(state, state.get("parameters") or settings)
            if regions
            else {"stage": state["stage"]}
        )
        return (
            gr.update(choices=region_choices, value=None),
            gr.update(choices=point_choices, value=None),
            gr.update(choices=clip_choices, value=None),
            gr.update(choices=gap_choices, value=None),
            data,
            report,
            summary_table(corpus),
            None,
            "",
        )

    def window(key, start, width):
        state = load_source(key)
        desired = max(0, sample(start))
        if desired >= state["frames"]:
            raise ValueError("The start is past the end of the audio.")
        end = min(state["frames"], desired + sample(width))
        path = corpus.directory(key) / "audio.wav"
        return render_timeline(path, state, desired, end), (
            RATE,
            audio_slice(path, desired, end, dtype="int16"),
        )

    def select_region(key, index):
        if index is None:
            return gr.skip(), gr.skip(), gr.skip(), None, ""
        state = load_source(key)
        row = state["regions"][int(index)]
        threshold = (state.get("parameters") or settings)["region_review_below"]
        low = row.get("low_confidence", row["confidence"] < threshold)
        note = (
            "Low confidence — flagged by the automatic classifier."
            if low else "Not flagged as low confidence."
        )
        note += f" Low-confidence threshold: {threshold:.3f}. This is a heuristic score, not a calibrated probability."
        return (
            seconds(row["start"]), seconds(row["end"]), row["label"],
            row["confidence"], note,
        )

    def listen_cut(key, point):
        state = load_source(key)
        point = int(point)
        a, b = max(0, point - 2 * RATE), min(state["frames"], point + 2 * RATE)
        wav = corpus.directory(key) / "audio.wav"
        before = (
            (RATE, audio_slice(wav, a, point, dtype="int16")) if a < point else None
        )
        after = (RATE, audio_slice(wav, point, b, dtype="int16")) if b > point else None
        fig = render_timeline(wav, state, a, b)
        fig.add_vline(x=seconds(point), line_color="#c2410c", line_width=2)
        return (
            before,
            after,
            (RATE, audio_slice(wav, a, b, dtype="int16")),
            fig,
            seconds(point),
        )

    def next_automatic_cut(key, current):
        state = load_source(key)
        points = sorted(
            {row[side] for row in state["segments"] for side in ("start", "end")}
        )
        point = next(
            (
                value
                for value in points
                if review_status(state, value) == "automatic"
                and (current is None or value > current)
            ),
            None,
        )
        if point is None:
            raise ValueError(
                "No further automatic cut points. Select a cut from the list to inspect it."
            )
        return (point, *listen_cut(key, point), "")

    def show_clip(key, clip_id):
        state = load_source(key)
        row = review.find(state["segments"], clip_id)
        a, b = row["start"], row["end"]
        asr = row["asr"]
        settings_used = state.get("parameters") or settings
        gated = quiet_frames(features_for(corpus, key), settings_used)
        details = {
            "snr": row["snr"],
            "agreement": asr.get("comparison"),
            "padding": padding_measurement(gated, a, b),
            "left_cut": review_status(state, a),
            "right_cut": review_status(state, b),
        }
        return (
            (
                RATE,
                audio_slice(corpus.directory(key) / "audio.wav", a, b, dtype="int16"),
            ),
            seconds(a),
            seconds(b),
            row["label"],
            asr.get("whisper", ""),
            asr.get("mms", ""),
            row["transcript"],
            details,
        )

    def mutate(key, actor, callback):
        if not str(actor or "").strip():
            raise ValueError("Enter the annotator’s name.")
        with corpus.lock(key):
            state = load_source(key)
            callback(state, actor.strip())
            corpus.save(state)
        return "Review saved."

    def save_region(key, actor, index, operation, at, label):
        return mutate(
            key,
            actor,
            lambda state, user: review.region_edit(
                state, user, int(index), operation, sample(at), label
            ),
        )

    def save_cut(key, actor, point, decision, at, note):
        def apply(state, user):
            if decision == "Move and approve":
                review.edit_boundary(
                    state, user, int(point), sample(at), note, state["parameters"]
                )
            else:
                review.approve_point(state, user, int(point), decision, note)

        return mutate(key, actor, apply)

    def save_clip(key, actor, clip_id, operation, start, end, label):
        return mutate(
            key,
            actor,
            lambda state, user: review.clip_edit(
                state,
                user,
                clip_id,
                operation,
                sample(start),
                sample(end),
                label,
                state["parameters"],
            ),
        )

    def save_annotation(key, actor, clip_id, transcript_action, text, quality_action):
        return mutate(
            key,
            actor,
            lambda state, user: review.annotate_clip(
                state, user, clip_id, transcript_action, text, quality_action
            ),
        )

    def save_gap(key, actor, gap, note):
        return mutate(
            key,
            actor,
            lambda state, user: review.resolve_gap(state, user, int(gap), note),
        )

    def listen_gap(key, gap):
        state = load_source(key)
        row = review.find(state["gaps"], int(gap))
        start = seconds(row["start"])
        return window(key, start, min(45, seconds(row["end"] - row["start"])))

    def save_evaluation(key, actor, start, minutes, annotation_minutes, *entries):
        return mutate(
            key,
            actor,
            lambda state, user: review.evaluate(
                state,
                user,
                sample(start),
                minutes,
                entries[:-1],
                entries[-1],
                annotation_minutes,
            ),
        )

    def export_selection(key, mode):
        if mode in (
            "Draft for selected source",
            "Automatic export for selected source",
        ):
            keys = [key]
        else:
            keys = [s["id"] for s in corpus.sources() if not s["source"]["preview"]]
        path = export(
            corpus,
            keys,
            destination,
            settings,
            final=mode in ("Final corpus", "Automatic export for selected source"),
        )
        gr.set_static_paths(paths=[path])
        return str(path)

    with gr.Blocks(
        title="Arabic Speech Corpus",
        theme=gr.themes.Soft(primary_hue="cyan"),
        css=CSS,
        analytics_enabled=False,
    ) as app:
        gr.HTML(
            '<div class="intro"><h1>Arabic Speech Corpus</h1><p>Source acquisition, listening and annotation</p></div>'
        )
        with gr.Row():
            source = gr.Dropdown(choices=choices(), label="Recording", scale=3)
            actor = gr.Textbox(
                label="Annotator name",
                placeholder="Name used in the audit log",
                scale=2,
            )
            refresh_btn = gr.Button("Refresh recording", scale=1)
        status = gr.Textbox(label="Activity", interactive=False)
        with gr.Tabs():
            with gr.Tab("Sources"):
                videos = gr.Dataframe(
                    headers=["Video", "Dialect", "Minutes", "Stage", "Clips", "Use"],
                    value=summary_table(corpus),
                    interactive=False,
                )
                with gr.Row():
                    url = gr.Textbox(label="Video URL", scale=3)
                    dialect = gr.Textbox(label="Arabic dialect", scale=1)
                permission = gr.Textbox(label="Permission and provenance notes")
                preview = gr.Checkbox(
                    label="Short demo source (excluded from final corpus)"
                )
                with gr.Row():
                    download = gr.Button("Download and extract WAV")
                    process_btn = gr.Button(
                        "Run or resume processing", variant="primary"
                    )
                checks = gr.JSON(label="Selected source validation")
            with gr.Tab("Regions"):
                with gr.Row():
                    t0 = gr.Number(value=0, label="Window starts at (s)")
                    width = gr.Slider(2, 45, value=24, label="Window length (s)")
                    view = gr.Button("Load audio window")
                timeline = gr.Plot(label="Waveform and spectral regions")
                window_audio = gr.Audio(label="Window playback", interactive=False)
                region = gr.Dropdown(label="Region")
                with gr.Row():
                    region_confidence = gr.Number(
                        label="Automatic region confidence (0–1)",
                        value=None,
                        precision=4,
                        interactive=False,
                    )
                    region_confidence_note = gr.Textbox(
                        label="Confidence information",
                        value="",
                        interactive=False,
                        scale=3,
                    )
                with gr.Row():
                    region_op = gr.Dropdown(
                        ["Label or approve", "Move right edge", "Split region"],
                        value="Label or approve",
                        label="Region action",
                    )
                    region_time = gr.Number(
                        value=0, label="Right edge or split time (s)"
                    )
                    region_label = gr.Dropdown(
                        LABELS, value="speech", label="Region label"
                    )
                    region_start = gr.Number(
                        value=0, label="Current start (s)", interactive=False
                    )
                    region_save = gr.Button("Save region", variant="primary")
            with gr.Tab("Cuts and gaps"):
                gr.Markdown(
                    "Cut inspection is optional. Automatic boundaries are used during processing and export."
                )
                cut = gr.Dropdown(label="Proposed or reviewed clip edge")
                with gr.Row():
                    cut_listen = gr.Button("Listen around cut")
                    cut_next = gr.Button("Inspect next automatic cut")
                cut_plot = gr.Plot(label="Cut position")
                across = gr.Audio(
                    label="Continuous playback across cut", interactive=False
                )
                with gr.Row():
                    before = gr.Audio(label="Before", interactive=False)
                    after = gr.Audio(label="After", interactive=False)
                with gr.Row():
                    decision = gr.Dropdown(
                        ["approved", "rejected", "Move and approve"],
                        value="approved",
                        label="Decision",
                    )
                    new_time = gr.Number(value=0, label="New cut time (s)")
                    cut_note = gr.Textbox(label="Listening notes")
                    cut_save = gr.Button("Save cut decision", variant="primary")
                gr.Markdown("### Uncovered speech or mixed audio")
                gap = gr.Dropdown(label="Interval")
                gap_play = gr.Button("Listen to the first 45 seconds")
                gap_audio = gr.Audio(
                    label="Uncovered interval playback", interactive=False
                )
                gap_note = gr.Textbox(label="Reason for exclusion")
                gap_save = gr.Button("Record reviewed exclusion")
            with gr.Tab("Clips and transcripts"):
                with gr.Row():
                    query = gr.Textbox(
                        label="Search by transcript, time, label or clip ID"
                    )
                    filter_name = gr.Dropdown(
                        [
                            "All clips",
                            "Automatic cuts",
                            "Uncertain SNR",
                            "ASR differences",
                        ],
                        value="All clips",
                        label="Filter",
                    )
                    filter_btn = gr.Button("Apply filter")
                clip_table = gr.Dataframe(
                    headers=[
                        "Clip ID",
                        "Start (s)",
                        "End (s)",
                        "Label",
                        "Quality",
                        "Transcript",
                    ],
                    interactive=False,
                )
                clip = gr.Dropdown(label="Clip")
                listen_clip = gr.Button("Load clip")
                clip_audio = gr.Audio(label="Clip playback", interactive=False)
                clip_details = gr.JSON(label="SNR, agreement and edge measurements")
                with gr.Row():
                    whisper = gr.Textbox(
                        label="Whisper large-v3",
                        lines=3,
                        interactive=False,
                        elem_classes="arabic",
                    )
                    mms = gr.Textbox(
                        label="Meta MMS",
                        lines=3,
                        interactive=False,
                        elem_classes="arabic",
                    )
                transcript = gr.Textbox(
                    label="Final Arabic transcript", lines=3, elem_classes="arabic"
                )
                with gr.Row():
                    transcript_action = gr.Dropdown(
                        [
                            "Keep",
                            "Approve text",
                            "Use Whisper",
                            "Use MMS",
                            "Mark difficult",
                        ],
                        value="Keep",
                        label="Transcript action",
                    )
                    quality_action = gr.Dropdown(
                        ["Keep", "Confirm automatic", "clean", "noisy"],
                        value="Keep",
                        label="Quality action",
                    )
                    review_save = gr.Button(
                        "Save transcript and quality", variant="primary"
                    )
                gr.Markdown("### Edit clip timing or label")
                with gr.Row():
                    clip_a = gr.Number(value=0, label="Start or split time (s)")
                    clip_b = gr.Number(value=5, label="End time (s)")
                    clip_label = gr.Dropdown(LABELS, value="speech", label="Clip label")
                with gr.Row():
                    clip_op = gr.Dropdown(
                        [
                            "Set bounds and label",
                            "Add",
                            "Split at start field",
                            "Merge with next",
                            "Delete",
                        ],
                        value="Set bounds and label",
                        label="Clip action",
                    )
                    clip_save = gr.Button("Save clip edit")
            with gr.Tab("Evaluation and export"):
                gr.Markdown(
                    "Optional course evaluation. Automatic export is available without a listening check or manual approval."
                )
                with gr.Row():
                    check_start = gr.Number(value=0, label="Evaluation starts at (s)")
                    minutes = gr.Number(value=0, label="Minutes spent on this check")
                    annotation_minutes = gr.Number(
                        label="Total annotation minutes for the whole source"
                    )
                with gr.Row():
                    counts = [
                        gr.Number(value=0, precision=0, label=name)
                        for name in (
                            "Regions checked",
                            "Wrong labels",
                            "Cuts checked",
                            "Word splits",
                            "Accepted transcripts checked",
                            "Accepted transcripts with errors",
                        )
                    ]
                errors = gr.Textbox(
                    label="Error examples (one per line)",
                    placeholder="123.45 | Reason for error",
                    lines=4,
                )
                eval_save = gr.Button("Save evaluation")
                with gr.Row():
                    mode = gr.Dropdown(
                        [
                            "Automatic export for selected source",
                            "Draft for selected source",
                            "Draft corpus",
                            "Final corpus",
                        ],
                        value="Automatic export for selected source",
                        label="Export mode",
                    )
                    export_btn = gr.Button("Build dataset ZIP", variant="primary")
                archive_file = gr.File(label="Download dataset and validation")

        dashboard_outputs = [
            region, cut, clip, gap, clip_table, checks, videos,
            region_confidence, region_confidence_note,
        ]
        refresh_inputs = [source, query, filter_name]
        refresh_safe = safe(refresh)
        for button in (refresh_btn, filter_btn):
            button.click(refresh_safe, refresh_inputs, dashboard_outputs)
        source.change(refresh_safe, refresh_inputs, dashboard_outputs)
        download.click(
            add,
            [url, dialect, permission, preview, actor],
            [source, videos, status],
            concurrency_id="writes",
        )
        process_btn.click(
            process, [source], [videos, status], concurrency_id="writes"
        ).success(refresh_safe, refresh_inputs, dashboard_outputs)
        view.click(safe(window), [source, t0, width], [timeline, window_audio])
        region.change(
            safe(select_region),
            [source, region],
            [region_start, region_time, region_label,
             region_confidence, region_confidence_note],
        )
        cut_listen.click(
            safe(listen_cut), [source, cut], [before, after, across, cut_plot, new_time]
        )
        listen_clip.click(
            safe(show_clip),
            [source, clip],
            [
                clip_audio,
                clip_a,
                clip_b,
                clip_label,
                whisper,
                mms,
                transcript,
                clip_details,
            ],
        )
        gap_play.click(
            safe(lambda key, point: listen_gap(key, point)[1]),
            [source, gap],
            [gap_audio],
        )
        for button, callback, inputs in (
            (region_save, save_region, [region, region_op, region_time, region_label]),
            (cut_save, save_cut, [cut, decision, new_time, cut_note]),
            (clip_save, save_clip, [clip, clip_op, clip_a, clip_b, clip_label]),
            (
                review_save,
                save_annotation,
                [clip, transcript_action, transcript, quality_action],
            ),
            (gap_save, save_gap, [gap, gap_note]),
            (
                eval_save,
                save_evaluation,
                [check_start, minutes, annotation_minutes, *counts, errors],
            ),
        ):
            button.click(
                safe(callback),
                [source, actor, *inputs],
                [status],
                concurrency_id="writes",
            ).success(refresh_safe, refresh_inputs, dashboard_outputs)
        export_btn.click(
            safe(export_selection),
            [source, mode],
            [archive_file],
            concurrency_id="writes",
        )
        cut_next.click(
            safe(next_automatic_cut),
            [source, cut],
            [cut, before, after, across, cut_plot, new_time, cut_note],
        )
    return app.queue(default_concurrency_limit=1)
