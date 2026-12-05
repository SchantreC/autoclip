"""Local Apple Vision OCR integration."""

import json
import logging
import os
import subprocess
from pathlib import Path

from backend.core import project_cancellation

logger = logging.getLogger(__name__)

# V8: Cancellation-aware subprocess execution
def run_analysis_process(command, **kwargs):
    project_cancellation.checkpoint()

    result = project_cancellation.run(
        command,
        **kwargs,
    )

    project_cancellation.checkpoint()
    return result



def find_ocr_executable(ffmpeg_path):
    """Locate the bundled native OCR executable."""
    resources = Path(ffmpeg_path).resolve().parent.parent

    candidates = [
        resources / "ocr" / "vision_ocr",
    ]

    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate

    return None


def recognize_frame(image_path, executable):
    """Return normalized text regions from one frame."""
    if executable is None:
        return None

    try:
        result = run_analysis_process(
            [str(executable), str(image_path)],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )

        regions = json.loads(result.stdout)

        if not isinstance(regions, list):
            return None

        return regions

    except (
        project_cancellation.ProjectDeleted,
        project_cancellation.JobStopped,
        project_cancellation.ServiceRestarted,
    ):
        raise

    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
    ) as error:
        logger.warning("Vision OCR failed: %s", error)
        return None


def extract_scene_frames(
    ffmpeg_path,
    video,
    scene_start,
    scene_duration,
    picture_graph,
    picture_label,
    output_dir,
    sample_count=3,
):
    """Extract framed video images before adding overlays."""
    if scene_duration <= 0:
        return []

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_count = max(1, min(5, int(sample_count)))
    interval = scene_duration / sample_count

    graph = (
        f"{picture_graph};"
        f"[{picture_label}]"
        f"fps=1/{interval:.6f},"
        f"scale=540:960[ocrframe]"
    )

    command = [
        str(ffmpeg_path),
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-ss", str(scene_start),
        "-i", str(video),
        "-filter_complex", graph,
        "-map", "[ocrframe]",
        "-t", str(scene_duration),
        "-frames:v", str(sample_count),
        "-an",
        str(output_dir / "frame_%03d.png"),
    ]

    try:
        run_analysis_process(
            command,
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )

        return sorted(output_dir.glob("frame_*.png"))

    except (
        project_cancellation.ProjectDeleted,
        project_cancellation.JobStopped,
        project_cancellation.ServiceRestarted,
    ):
        raise

    except (
        OSError,
        subprocess.SubprocessError,
    ) as error:
        logger.warning(
            "OCR frame extraction failed: %s", error
        )
        return []


def analyze_draft_headline(ffmpeg_path, video, draft, w, h):
    """Choose a stable headline position for a portrait draft."""
    import tempfile

    from backend.services.studio import packaging_render
    from backend.services.studio import smart_position
    from backend.services.studio import audio

    if (w, h) != (1080, 1920):
        return 220

    executable = find_ocr_executable(ffmpeg_path)

    if executable is None:
        logger.info("Vision OCR unavailable; using default headline")
        return 220

    scenes = list(draft.scenes)

    if not scenes:
        return 220

    # Analyze at most three representative scenes.
    if len(scenes) > 3:
        scenes = [
            scenes[0],
            scenes[len(scenes) // 2],
            scenes[-1],
        ]

    results = []

    with tempfile.TemporaryDirectory(
        prefix="ac-smart-headline-"
    ) as folder:

        for index, scene in enumerate(scenes):
            picture, label = packaging_render.picture_only(
                draft, scene, w, h
            )

            frames = extract_scene_frames(
                ffmpeg_path=ffmpeg_path,
                video=video,
                scene_start=scene.start,
                scene_duration=audio.scene_duration(scene),
                picture_graph=picture,
                picture_label=label,
                output_dir=Path(folder) / str(index),
                sample_count=3,
            )

            for frame in frames:
                regions = recognize_frame(frame, executable)

                if regions is not None:
                    results.append(regions)

    if not results:
        return 220

    selected, scores = smart_position.choose_headline_position(
        results
    )

    logger.info(
        "V8 smart headline: %spx; frames=%s; scores=%s",
        selected,
        len(results),
        scores,
    )

    return selected
