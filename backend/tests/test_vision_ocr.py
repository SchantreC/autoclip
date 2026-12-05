"""V8 local OCR cancellation regression tests."""

import subprocess

import pytest

from backend.core import project_cancellation as cancel
from backend.services.studio import vision_ocr


@pytest.mark.parametrize(
    "error_type",
    [
        cancel.ProjectDeleted,
        cancel.JobStopped,
        cancel.ServiceRestarted,
    ],
)
def test_ocr_propagates_cancellation(monkeypatch, error_type):
    def interrupted(*args, **kwargs):
        if error_type is cancel.ServiceRestarted:
            raise error_type()
        raise error_type("v8-test")

    monkeypatch.setattr(
        vision_ocr,
        "run_analysis_process",
        interrupted,
    )

    with pytest.raises(error_type):
        vision_ocr.recognize_frame(
            "test.png",
            "vision_ocr",
        )


@pytest.mark.parametrize(
    "error_type",
    [
        cancel.ProjectDeleted,
        cancel.JobStopped,
        cancel.ServiceRestarted,
    ],
)
def test_ffmpeg_propagates_cancellation(
    monkeypatch, tmp_path, error_type
):
    def interrupted(*args, **kwargs):
        if error_type is cancel.ServiceRestarted:
            raise error_type()
        raise error_type("v8-test")

    monkeypatch.setattr(
        vision_ocr,
        "run_analysis_process",
        interrupted,
    )

    with pytest.raises(error_type):
        vision_ocr.extract_scene_frames(
            ffmpeg_path="ffmpeg",
            video="test.mp4",
            scene_start=0,
            scene_duration=10,
            picture_graph="[0:v]null[base]",
            picture_label="base",
            output_dir=tmp_path,
        )


def test_ocr_handles_normal_process_failure(monkeypatch):
    def failed(*args, **kwargs):
        raise subprocess.CalledProcessError(
            1, "vision_ocr"
        )

    monkeypatch.setattr(
        vision_ocr,
        "run_analysis_process",
        failed,
    )

    assert vision_ocr.recognize_frame(
        "test.png",
        "vision_ocr",
    ) is None


def test_live_ocr_subprocess_cancellation(
    monkeypatch, tmp_path
):
    import sys
    import threading
    import time

    monkeypatch.setenv(
        "AUTOCLIP_DATA_DIR",
        str(tmp_path / "data"),
    )

    project_id = "v8-ocr-live-test"
    project = (
        tmp_path / "data" / "projects" / project_id
    )
    (project / "metadata").mkdir(parents=True)

    ready = tmp_path / "child_ready"
    finished = tmp_path / "child_finished"
    results = []

    command = [
        sys.executable,
        "-c",
        "import pathlib, time; "
        f"pathlib.Path({str(ready)!r}).touch(); "
        "time.sleep(30); "
        f"pathlib.Path({str(finished)!r}).touch()",
    ]

    def worker():
        try:
            with cancel.bind(project_id):
                vision_ocr.run_analysis_process(
                    command,
                    capture_output=True,
                    timeout=40,
                    check=True,
                )
            results.append("completed")
        except cancel.JobStopped:
            results.append("stopped")
        except Exception as error:
            results.append(type(error).__name__)

    thread = threading.Thread(
        target=worker,
        daemon=True,
    )
    thread.start()

    try:
        deadline = time.monotonic() + 5

        while not ready.exists():
            if time.monotonic() >= deadline:
                pytest.fail("Subprocess did not start")
            time.sleep(0.05)

        cancel.stop(project_id)
        thread.join(timeout=10)

        assert not thread.is_alive()
        assert results == ["stopped"]
        assert not finished.exists()
    finally:
        if thread.is_alive():
            cancel.stop(project_id)
            thread.join(timeout=45)
