from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .label_utils import canonicalize_group_labels, group_set_key, split_group_labels
from .metrics import parse_output_to_quads


def build_group_order(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Build a preferred label ordering prior from (cleaned or raw) gold outputs.

    Returns a mapping: set_key -> preferred ordered labels list
    where set_key is a '|' joined canonical label set (e.g. 'Racism|Sexism').
    """

    counts: dict[str, Counter[str]] = {}

    for ex in records:
        out = ex.get("output") or ""
        for _t, _a, group_raw, _h in parse_output_to_quads(out):
            labels_raw = split_group_labels(group_raw)
            labels = canonicalize_group_labels(labels_raw)
            # Special-case: non-hate only.
            if len(labels) == 1 and labels[0] == "non-hate":
                key = "non-hate"
                order = "non-hate"
            else:
                labels = [x for x in labels if x != "non-hate"]
                if not labels:
                    key = "non-hate"
                    order = "non-hate"
                else:
                    key = group_set_key(labels)
                    # Preserve observed order (after canonicalization + de-dup in order).
                    dedup_in_order: list[str] = []
                    for x in labels:
                        if x not in dedup_in_order:
                            dedup_in_order.append(x)
                    order = ",".join(dedup_in_order)

            counts.setdefault(key, Counter())[order] += 1

    prior: dict[str, list[str]] = {}
    for key, c in counts.items():
        # Pick the most common ordering; tie-break by lexicographic order for determinism.
        best_order, _best_n = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0]
        prior[key] = best_order.split(",")

    return prior


def save_group_order(group_order: dict[str, list[str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(group_order, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_group_order(path: str | Path) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))

