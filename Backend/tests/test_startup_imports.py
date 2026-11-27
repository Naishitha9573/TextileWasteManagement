import os
import subprocess
import sys
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_main_import_defers_optional_report_and_ai_stacks():
    env = os.environ.copy()
    env["DATABASE_URL"] = "sqlite://"
    env["SECRET_KEY"] = "startup-import-test-only"
    env["MONGODB_URL"] = ""
    script = """
import sys
import main

for module in (
    "app.ai.train",
    "app.ai.inference_service",
    "app.ai.deepfashion_service",
    "reportlab",
    "openpyxl",
    "torch",
):
    assert module not in sys.modules, f"{module} loaded during main import"
"""

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=BACKEND_DIR,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"
