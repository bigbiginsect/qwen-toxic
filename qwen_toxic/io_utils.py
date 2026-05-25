from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json_list(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}, got: {type(data)}")
    for i, item in enumerate(data[:3]):
        if not isinstance(item, dict):
            raise ValueError(f"Expected list items to be dict, got item[{i}]={type(item)}")
    return data


def save_txt_lines(lines: list[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for line in lines:
            f.write(line.rstrip("\n") + "\n")

