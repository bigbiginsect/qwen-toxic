from __future__ import annotations

import re
from collections.abc import Iterable


CANON_GROUP_LABELS = ["Region", "Racism", "Sexism", "LGBTQ", "others", "non-hate"]
_CANON_SET = {x.lower(): x for x in CANON_GROUP_LABELS}

# Common aliases / typos observed in model outputs or noisy data.
GROUP_ALIASES = {
    "region": "Region",
    "地域": "Region",
    "racism": "Racism",
    "种族": "Racism",
    "sexism": "Sexism",
    "sexis": "Sexism",
    "sexis.": "Sexism",
    "sexism": "Sexism",
    "sexist": "Sexism",
    "sexis": "Sexism",
    "sexi": "Sexism",
    "sex": "Sexism",
    "sex is": "Sexism",
    "sex-is": "Sexism",
    "lgbtq": "LGBTQ",
    "lgbt": "LGBTQ",
    "lgbtq+": "LGBTQ",
    "lgbt+": "LGBTQ",
    "同性恋": "LGBTQ",
    "others": "others",
    "other": "others",
    "其他": "others",
    "non-hate": "non-hate",
    "non hate": "non-hate",
    "nonhate": "non-hate",
}

HATE_ALIASES = {
    "hate": "hate",
    "hateful": "hate",
    "toxic": "hate",
    "non-hate": "non-hate",
    "non hate": "non-hate",
    "nonhate": "non-hate",
    "not hate": "non-hate",
}

_SEP_RE = re.compile(r"[,，/、;；\t]+")


def normalize_hateful(text: str | None) -> str:
    s = (text or "").strip().lower().replace("_", "-")
    s = re.sub(r"\s+", " ", s)
    if not s:
        return "non-hate"
    if s in HATE_ALIASES:
        return HATE_ALIASES[s]
    if s.startswith("non"):
        return "non-hate"
    if "hate" in s:
        return "hate"
    return "non-hate"


def split_group_labels(text: str | None) -> list[str]:
    s = (text or "").strip()
    if not s:
        return ["non-hate"]
    s = s.replace("，", ",")
    parts = [p.strip() for p in _SEP_RE.split(s) if p.strip()]
    return parts if parts else ["non-hate"]


def canonicalize_group_labels(labels: Iterable[str]) -> list[str]:
    out: list[str] = []
    for raw in labels:
        s = (raw or "").strip()
        if not s:
            continue
        key = s.lower()
        canon = GROUP_ALIASES.get(key) or _CANON_SET.get(key) or s
        if canon not in CANON_GROUP_LABELS:
            continue
        if canon not in out:
            out.append(canon)
    return out if out else ["non-hate"]


def group_set_key(labels: Iterable[str]) -> str:
    canon = canonicalize_group_labels(labels)
    uniq = sorted(set(canon), key=lambda x: CANON_GROUP_LABELS.index(x) if x in CANON_GROUP_LABELS else 999)
    return "|".join(uniq)


def order_group_labels(
    labels: Iterable[str],
    group_order: dict[str, list[str]] | None = None,
    *,
    preserve_order: bool = True,
) -> list[str]:
    canon = canonicalize_group_labels(labels)

    # If it's non-hate only, always keep it as-is.
    if len(canon) == 1 and canon[0] == "non-hate":
        return ["non-hate"]

    if preserve_order:
        # Keep the original label order (after canonicalization and de-dup) as much as possible.
        canon = [x for x in canon if x != "non-hate"]
        return canon if canon else ["non-hate"]

    # Drop non-hate if combined with other labels.
    canon = [x for x in canon if x != "non-hate"] or ["non-hate"]

    # Apply learned prior order for this label set if provided.
    if group_order:
        key = group_set_key(canon)
        preferred = group_order.get(key)
        if preferred:
            # Keep only labels in this set and preserve preferred ordering.
            wanted = set(canon)
            ordered = [x for x in preferred if x in wanted]
            if len(ordered) == len(wanted):
                return ordered

    # Fallback: deterministic canonical order.
    return sorted(set(canon), key=lambda x: CANON_GROUP_LABELS.index(x) if x in CANON_GROUP_LABELS else 999)


def normalize_group(
    text: str | None,
    group_order: dict[str, list[str]] | None = None,
    *,
    preserve_order: bool = True,
) -> str:
    labels = split_group_labels(text)
    ordered = order_group_labels(labels, group_order=group_order, preserve_order=preserve_order)
    return ", ".join(ordered) if len(ordered) > 1 else ordered[0]
