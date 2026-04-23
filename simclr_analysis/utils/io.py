from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Mapping

import torch


def ensure_directory(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def write_json(path: str | Path, payload: Mapping[str, object]) -> None:
    destination = Path(path)
    destination.write_text(json.dumps(payload, indent=2) + "\n")


def read_json(path: str | Path) -> dict[str, object]:
    return json.loads(Path(path).read_text())


def write_text(path: str | Path, content: str) -> None:
    Path(path).write_text(content)


def write_csv(path: str | Path, rows: Iterable[Mapping[str, object]]) -> None:
    row_list = list(rows)
    destination = Path(path)
    if not row_list:
        destination.write_text("")
        return

    fieldnames = list(row_list[0].keys())
    with destination.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(row_list)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    destination = Path(path)
    if not destination.exists():
        return []
    with destination.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader)


def append_csv_row(path: str | Path, row: Mapping[str, object], fieldnames: list[str] | None = None) -> None:
    destination = Path(path)
    resolved_fieldnames = fieldnames or list(row.keys())
    write_header = not destination.exists() or destination.stat().st_size == 0

    with destination.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=resolved_fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(path: str | Path, payload: Mapping[str, object]) -> None:
    destination = Path(path)
    torch.save(dict(payload), destination)
