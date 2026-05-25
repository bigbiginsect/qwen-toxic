from __future__ import annotations

import difflib
from dataclasses import dataclass


Quad = tuple[str, str, str, str]  # (Target, Argument, Targeted Group, Hateful)


def parse_output_to_quads(output: str) -> list[Quad]:
    s = (output or "").strip()
    if s.endswith("[END]"):
        s = s[: -len("[END]")].strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split("[SEP]") if p.strip()]
    quads: list[Quad] = []
    for p in parts:
        fields = [f.strip() for f in p.split("|")]
        if len(fields) != 4:
            # Skip malformed quad to avoid crashing evaluation.
            continue
        quads.append((fields[0], fields[1], fields[2], fields[3]))
    return quads


def _similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a or "", b or "").ratio()


def _soft_match(pred: Quad, gold: Quad, threshold: float = 0.5) -> bool:
    p_t, p_a, p_g, p_h = pred
    g_t, g_a, g_g, g_h = gold
    if p_g != g_g or p_h != g_h:
        return False
    return _similarity(p_t, g_t) > threshold and _similarity(p_a, g_a) > threshold


def _max_bipartite_matches(preds: list[Quad], golds: list[Quad], match_fn) -> int:
    # Small sizes (<=4) in this task; brute-force DFS is fine.
    used = [False] * len(golds)

    def dfs(i: int) -> int:
        if i >= len(preds):
            return 0
        best = dfs(i + 1)  # skip current pred
        for j, g in enumerate(golds):
            if used[j]:
                continue
            if not match_fn(preds[i], g):
                continue
            used[j] = True
            best = max(best, 1 + dfs(i + 1))
            used[j] = False
        return best

    return dfs(0)


@dataclass
class F1Result:
    precision: float
    recall: float
    f1: float
    tp: int
    pred_n: int
    gold_n: int


def f1_from_counts(tp: int, pred_n: int, gold_n: int) -> F1Result:
    p = tp / pred_n if pred_n else 0.0
    r = tp / gold_n if gold_n else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return F1Result(precision=p, recall=r, f1=f1, tp=tp, pred_n=pred_n, gold_n=gold_n)


def score_outputs(
    pred_lines: list[str],
    gold_lines: list[str],
    soft_threshold: float = 0.5,
) -> tuple[F1Result, F1Result, float]:
    if len(pred_lines) != len(gold_lines):
        raise ValueError(f"pred_lines={len(pred_lines)} != gold_lines={len(gold_lines)}")

    hard_tp = hard_pred_n = hard_gold_n = 0
    soft_tp = soft_pred_n = soft_gold_n = 0

    for pred_s, gold_s in zip(pred_lines, gold_lines, strict=True):
        preds = parse_output_to_quads(pred_s)
        golds = parse_output_to_quads(gold_s)

        hard_pred_n += len(preds)
        hard_gold_n += len(golds)
        hard_tp += _max_bipartite_matches(preds, golds, lambda p, g: p == g)

        soft_pred_n += len(preds)
        soft_gold_n += len(golds)
        soft_tp += _max_bipartite_matches(
            preds, golds, lambda p, g: _soft_match(p, g, threshold=soft_threshold)
        )

    hard = f1_from_counts(hard_tp, hard_pred_n, hard_gold_n)
    soft = f1_from_counts(soft_tp, soft_pred_n, soft_gold_n)
    avg = (hard.f1 + soft.f1) / 2
    return hard, soft, avg

