import subprocess
import sys
from pathlib import Path

import pytest


GUI_RELEASE_URL = (
    "https://github.com/niB-gnaW/FLApy_GUI_official/releases/tag/v0.1.3"
)
REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "imports",
    [
        "import FLApy; import FLApy; import FLApy.LAHanalysis",
        "import FLApy.LAHanalysis; import FLApy",
    ],
)
def test_import_recommends_gui_once_without_changing_stdout(imports):
    result = subprocess.run(
        [sys.executable, "-B", "-c", imports + "; print('FLApy import OK')"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )

    assert result.stdout == "FLApy import OK\n"
    assert result.stderr.count(GUI_RELEASE_URL) == 1
    assert "recommend" in result.stderr.lower()
    assert "FLApy Desktop" in result.stderr


def test_spawned_worker_does_not_repeat_gui_notice():
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """
import multiprocessing

worker = multiprocessing.get_context("spawn").Process(
    target=__import__, args=("FLApy",)
)
worker.start()
worker.join(60)
if worker.is_alive():
    worker.terminate()
    worker.join()
    raise RuntimeError("FLApy worker import timed out")
assert worker.exitcode == 0, worker.exitcode
print("Worker import OK")
""",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
        timeout=90,
    )

    assert result.stdout == "Worker import OK\n"
    assert GUI_RELEASE_URL not in result.stderr
    assert "FLApy Desktop" not in result.stderr
