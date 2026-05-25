from __future__ import annotations

import difflib
import re

from .label_utils import normalize_group, normalize_hateful


_PIPE_RE = re.compile(r"\s*\|\s*")
_SEP_RE = re.compile(r"\s*\[SEP\]\s*", re.IGNORECASE)
_END_RE = re.compile(r"\s*\[END\]\s*", re.IGNORECASE)
_MULTI_SPACE_RE = re.compile(r"[ \t\u00A0]+")
_QUAD_RE = re.compile(
    r"([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*([^|]+?)\s*\|\s*(hate|hateful|toxic|non[- ]?hate)\b",
    re.IGNORECASE,
)
_THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)

DEFAULT_OUTPUT = "NULL | NULL | non-hate | non-hate [END]"

_NON_HATE = "non-hate"
_HATE = "hate"
_NULL = "NULL"


_KW_LGBTQ = re.compile(r"(同性恋|同恋|基佬|拉拉|gay|les|lgbtq?\+?|跨性别|变性)", re.IGNORECASE)
_KW_RACISM = re.compile(r"(黑人|白人|黄种|黑鬼|阿三|印度人|老外)", re.IGNORECASE)
_KW_SEXISM = re.compile(r"(女人|女的|女生|妇女|母狗|婊|贱人|普信男|直男|男人婆)", re.IGNORECASE)
_KW_REGION = re.compile(
    r"(地域|地域歧视|外地人|本地人|南方人|北方人|东北|河南|河北|山东|山西|陕西|四川|重庆|广东|广西|新疆|西藏|内蒙古|北京|上海|天津|湖北|湖南|江西|福建|浙江|江苏|安徽|云南|贵州|甘肃|青海|宁夏|香港|台湾|澳门)",
    re.IGNORECASE,
)


def is_default_output(text: str | None) -> bool:
    return (text or "").strip() == DEFAULT_OUTPUT


def _infer_group_from_text(text: str) -> str:
    s = str(text or "")
    labels: list[str] = []
    if _KW_LGBTQ.search(s):
        labels.append("LGBTQ")
    if _KW_RACISM.search(s):
        labels.append("Racism")
    if _KW_SEXISM.search(s):
        labels.append("Sexism")
    if _KW_REGION.search(s):
        labels.append("Region")
    if not labels:
        return "others"
    return ", ".join(labels)


def _snap_span_to_source(span: str, source_text: str, *, min_ratio: float) -> str:
    span = (span or "").strip()
    if not span:
        return _NULL
    # Keep NULL as-is.
    if span.upper() == _NULL:
        return _NULL
    if not source_text:
        return span
    if span in source_text:
        return span

    # A cheap "alignment": find the longest matching block and snap to a nearby window.
    # This often fixes minor paraphrases/typos and improves hard matching when gold spans are substrings.
    try:
        sm = difflib.SequenceMatcher(None, source_text, span)
        match = sm.find_longest_match(0, len(source_text), 0, len(span))
        if match.size <= 0:
            return span
        start = match.a - match.b
        span_len = len(span)
        start = max(0, min(start, max(0, len(source_text) - span_len)))

        best = span
        best_ratio = 0.0

        # Allow a small length mismatch (missing/extra chars) as well.
        for cand_len in range(max(1, span_len - 2), span_len + 3):
            # Center around the aligned start; try small shifts.
            for delta in (-2, -1, 0, 1, 2):
                s2 = start + delta
                if s2 < 0 or s2 + cand_len > len(source_text):
                    continue
                cand = source_text[s2 : s2 + cand_len]
                ratio = difflib.SequenceMatcher(None, cand, span).ratio()
                if ratio > best_ratio:
                    best_ratio, best = ratio, cand

        return best if best_ratio >= min_ratio else span
    except Exception:
        return span


def normalize_gold_output(
    text: str | None,
    *,
    source_text: str | None = None,
    group_order: dict[str, list[str]] | None = None,
    preserve_group_order: bool = True,
    snap_spans_to_source: bool = False,
) -> str:
    """Normalize gold outputs (for local validation / checkpoint selection).

    - Canonicalize Targeted Group labels (e.g. fix typos like 'Sexis').
    - Canonicalize 'hate'/'non-hate' values.
    - Apply an optional multi-label ordering prior.
    """

    if text is None:
        return DEFAULT_OUTPUT

    s = str(text).strip()
    s = s.replace("｜", "|").replace("丨", "|")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # Some reasoning models may emit <think>...</think> tags; strip them for scoring.
    s = _THINK_RE.sub("", s)
    s = s.replace("<think>", "").replace("</think>", "")
    m_end = _END_RE.search(s)
    if m_end:
        s = s[: m_end.start()].rstrip()

    quads: list[str] = []
    seen = set()

    pieces = [p.strip() for p in _SEP_RE.split(s) if p.strip()] or [s.strip()]
    for piece in pieces:
        flat = re.sub(r"\s+", " ", piece).strip()
        # Gold should be well-formed; parse per-piece to avoid leaking '[SEP]' into target.
        m = _QUAD_RE.search(flat)
        if not m:
            continue
        target = (m.group(1) or "").strip() or _NULL
        argument = (m.group(2) or "").strip() or _NULL
        group = normalize_group(m.group(3), group_order=group_order, preserve_order=preserve_group_order)
        hateful = normalize_hateful(m.group(4))

        if hateful == _NON_HATE:
            group = _NON_HATE
        elif group == _NON_HATE:
            # Gold should not contain this, but keep output consistent.
            group = "others"

        if snap_spans_to_source and source_text:
            # For very short spans, require higher similarity to avoid snapping to wrong substring.
            if target.upper() != _NULL:
                t_min_ratio = 0.9 if len(target) <= 4 else 0.75
                target = _snap_span_to_source(target, source_text, min_ratio=t_min_ratio)
            if argument.upper() != _NULL:
                a_min_ratio = 0.8 if len(argument) <= 6 else 0.7
                argument = _snap_span_to_source(argument, source_text, min_ratio=a_min_ratio)

        quad = f"{target} | {argument} | {group} | {hateful}"
        if quad in seen:
            continue
        seen.add(quad)
        quads.append(quad)

    return (" [SEP] ".join(quads) + " [END]") if quads else DEFAULT_OUTPUT


def normalize_output(
    text: str | None,
    *,
    source_text: str | None = None,
    group_order: dict[str, list[str]] | None = None,
    preserve_group_order: bool = True,
    snap_spans_to_source: bool = False,
    heuristic_group_fallback: bool = True,
) -> str:
    """Best-effort normalization to the required submission format.

    Notes:
    - Only normalizes separators/spaces and common fullwidth variants.
    - Keeps spans (Target/Argument) as-is as much as possible.
    """

    if text is None:
        return DEFAULT_OUTPUT

    s = str(text).strip()
    s = s.replace("｜", "|").replace("丨", "|")

    # Drop common special tokens that sometimes leak into generations.
    for tok in ["<|endoftext|>", "<|im_end|>", "</s>"]:
        s = s.replace(tok, "")
    # Strip <think>...</think> (and stray tags) sometimes emitted by reasoning models.
    s = _THINK_RE.sub("", s)
    s = s.replace("<think>", "").replace("</think>", "")

    # Normalize newlines.
    s = s.replace("\r\n", "\n").replace("\r", "\n")

    # Cut at first [END] if present (case-insensitive).
    m_end = _END_RE.search(s)
    if m_end:
        s = s[: m_end.start()].rstrip()

    # Try to extract well-formed quads and rebuild strictly in one-line format.
    quads: list[str] = []
    seen = set()

    src = source_text or ""
    pieces = [p.strip() for p in _SEP_RE.split(s) if p.strip()] or [s.strip()]
    for piece in pieces:
        flat = re.sub(r"\s+", " ", piece).strip()
        matches = list(_QUAD_RE.finditer(flat))
        for m in matches:
            target = (m.group(1) or "").strip() or _NULL
            argument = (m.group(2) or "").strip() or _NULL
            group = normalize_group(m.group(3), group_order=group_order, preserve_order=preserve_group_order)
            hateful = normalize_hateful(m.group(4))

            # Enforce basic consistency, but never flip a 'hate' prediction to 'non-hate'
            # just because the group label is missing.
            if hateful == _NON_HATE:
                group = _NON_HATE
            elif group == _NON_HATE:
                if heuristic_group_fallback and src:
                    inferred = _infer_group_from_text(src + " " + target + " " + argument)
                    group = normalize_group(inferred, group_order=group_order, preserve_order=preserve_group_order)
                if group == _NON_HATE:
                    group = "others"

            if snap_spans_to_source and src:
                # For very short spans, require higher similarity to avoid snapping to wrong substring.
                t_min_ratio = 0.9 if len(target) <= 4 else 0.75
                a_min_ratio = 0.8 if len(argument) <= 6 else 0.7
                target = _snap_span_to_source(target, src, min_ratio=t_min_ratio)
                argument = _snap_span_to_source(argument, src, min_ratio=a_min_ratio)

            quad = f"{target} | {argument} | {group} | {hateful}"
            if quad in seen:
                continue
            seen.add(quad)
            quads.append(quad)

    if not quads:
        return DEFAULT_OUTPUT

    # The task caps at 4 quads per sample; keep deterministically.
    return " [SEP] ".join(quads[:4]) + " [END]"
