from __future__ import annotations

import random
from collections import defaultdict
from typing import Any

from .metrics import parse_output_to_quads


def _split_key(ex: dict[str, Any]) -> tuple[int, int, str]:
    """A lightweight stratification key for this task.

    - has_hate: whether any quad is hateful
    - n_quads: number of quads (1..4)
    - primary_group: the first non-'non-hate' group in gold, else 'non-hate'
    """

    quads = parse_output_to_quads(ex.get("output") or "")
    n_quads = max(1, len(quads))
    has_hate = 1 if any(q[3] == "hate" for q in quads) else 0

    primary_group = "non-hate"
    for _t, _a, g, h in quads:
        if h == "hate" and g and g != "non-hate":
            primary_group = g
            break
    return (has_hate, n_quads, primary_group)


def split_train_val(
    records: list[dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
    strategy: str = "random",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if val_ratio <= 0:
        return list(records), []

    n = len(records)
    val_size = max(1, int(n * val_ratio))
    rng = random.Random(seed)

    if strategy == "random":
        shuffled = list(records)
        rng.shuffle(shuffled)
        return shuffled[val_size:], shuffled[:val_size]

    if strategy != "stratified":
        raise ValueError(f"Unknown val split strategy: {strategy}")

    buckets: dict[tuple[int, int, str], list[dict[str, Any]]] = defaultdict(list)
    for ex in records:
        buckets[_split_key(ex)].append(ex)

    # Shuffle within each bucket deterministically.
    for key in sorted(buckets.keys()):
        rng.shuffle(buckets[key])

    # Initial per-bucket allocation (floor), then distribute remaining slots.
    alloc: dict[tuple[int, int, str], int] = {}
    for key, items in buckets.items():
        alloc[key] = int(len(items) * val_ratio)

    total = sum(alloc.values())
    # Ensure we don't end up with empty val when val_ratio is small.
    if total == 0:
        # Pick from largest buckets first.
        for key, items in sorted(buckets.items(), key=lambda kv: -len(kv[1])):
            if total >= val_size:
                break
            alloc[key] = min(len(items), alloc[key] + 1)
            total += 1

    # Adjust up/down to match val_size.
    while total < val_size:
        # Add to buckets with remaining capacity, largest-first.
        candidates = [k for k, items in buckets.items() if alloc.get(k, 0) < len(items)]
        if not candidates:
            break
        key = sorted(candidates, key=lambda k: (-(len(buckets[k]) - alloc.get(k, 0)), k))[0]
        alloc[key] = alloc.get(key, 0) + 1
        total += 1

    while total > val_size:
        # Remove from buckets that have >0 allocated, largest-first.
        candidates = [k for k, a in alloc.items() if a > 0]
        if not candidates:
            break
        key = sorted(candidates, key=lambda k: (alloc[k], len(buckets[k]), k), reverse=True)[0]
        alloc[key] -= 1
        total -= 1

    val: list[dict[str, Any]] = []
    train: list[dict[str, Any]] = []
    for key in sorted(buckets.keys()):
        k = alloc.get(key, 0)
        items = buckets[key]
        val.extend(items[:k])
        train.extend(items[k:])

    # Final shuffle to avoid bucket ordering artifacts.
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val

