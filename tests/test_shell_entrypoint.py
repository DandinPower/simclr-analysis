from pathlib import Path
import os
import subprocess
import textwrap


def test_full_analysis_shell_entrypoint_hands_off_to_python(tmp_path: Path):
    capture_file = tmp_path / "captured_args.txt"
    python_path = Path.cwd() / ".venv" / "bin" / "python"
    backup_path = python_path.with_name("python.codex-test-backup")
    python_path.rename(backup_path)
    python_path.write_text(
        textwrap.dedent(
            """#!/usr/bin/env bash
            set -euo pipefail
            printf '%s\n' "$@" > "${CAPTURE_FILE}"
            exit 0
            """
        )
    )
    python_path.chmod(0o755)

    env = os.environ.copy()
    env.update(
        {
            "CAPTURE_FILE": str(capture_file),
            "BATCH_SIZE_GRID": "32",
            "OUTPUT_ROOT": str(tmp_path / "outputs"),
            "DATA_DIR": str(tmp_path / "data"),
            "DEVICE": "cpu",
            "SEED": "7",
            "NUM_WORKERS": "0",
            "SSL_EPOCHS": "1",
            "LINEAR_PROBE_EPOCHS": "1",
            "SUPERVISED_EPOCHS": "1",
            "KNN_EVERY": "1",
            "FORCE_RERUN": "1",
            "DOWNLOAD_FLAG": "false",
        }
    )
    try:
        subprocess.run(
            ["bash", "full_analysis.sh"],
            cwd=Path.cwd(),
            check=True,
            env=env,
        )
    finally:
        python_path.unlink()
        backup_path.rename(python_path)

    captured = capture_file.read_text().splitlines()
    assert "-m" in captured
    assert "simclr_analysis.recipes.full_analysis" in captured
    assert "--output-root" in captured
    assert str(tmp_path / "outputs") in captured
    assert "--batch-size-grid" in captured
    assert "32" in captured
    assert "--force-rerun" in captured
    assert "--no-download" in captured
