from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .normalize import is_default_output, normalize_output


@dataclass(frozen=True)
class DecodeConfig:
    do_sample: bool = False
    temperature: float = 0.2
    top_p: float = 0.9
    num_beams: int = 1


def _model_device(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except Exception:
        # Best-effort fallback; some wrappers may not expose parameters().
        return getattr(model, "device", torch.device("cpu"))


def generate_raw_texts(
    model,
    tokenizer,
    prompts: list[str],
    *,
    batch_size: int,
    max_input_length: int,
    max_new_tokens: int,
    decode: DecodeConfig,
    progress_cb: Callable[[int, int], None] | None = None,
    progress_every: int = 0,
) -> list[str]:
    out: list[str] = []
    bs = max(1, int(batch_size))
    total = len(prompts)
    device = _model_device(model)

    for start in range(0, total, bs):
        batch_prompts = prompts[start : start + bs]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
        )
        if device.type == "cuda":
            inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            gen_kwargs = dict(
                max_new_tokens=max_new_tokens,
                do_sample=decode.do_sample,
                temperature=decode.temperature if decode.do_sample else None,
                top_p=decode.top_p if decode.do_sample else None,
                num_beams=decode.num_beams,
            )
            eos_id = getattr(tokenizer, "eos_token_id", None)
            if eos_id is not None:
                gen_kwargs["eos_token_id"] = eos_id
            pad_id = getattr(tokenizer, "pad_token_id", None)
            if pad_id is not None:
                gen_kwargs["pad_token_id"] = pad_id
            gen = model.generate(**inputs, **gen_kwargs)

        input_len = inputs["input_ids"].shape[1]
        for i in range(gen.size(0)):
            out.append(tokenizer.decode(gen[i][input_len:], skip_special_tokens=True))

        if progress_cb and progress_every and (start // bs) % int(progress_every) == 0:
            progress_cb(min(start + bs, total), total)

    return out


def normalize_raw_texts(
    raw_texts: list[str],
    *,
    contents: list[str],
    group_order: dict[str, list[str]] | None,
    preserve_group_order: bool,
    snap_spans_to_source: bool,
    heuristic_group_fallback: bool,
) -> tuple[list[str], list[int]]:
    if len(raw_texts) != len(contents):
        raise ValueError(f"raw_texts={len(raw_texts)} != contents={len(contents)}")

    out_lines: list[str] = []
    failed: list[int] = []
    for i, raw in enumerate(raw_texts):
        norm = normalize_output(
            raw,
            source_text=contents[i],
            group_order=group_order,
            preserve_group_order=preserve_group_order,
            snap_spans_to_source=snap_spans_to_source,
            heuristic_group_fallback=heuristic_group_fallback,
        )
        out_lines.append(norm)
        if is_default_output(norm):
            failed.append(i)
    return out_lines, failed


def _retry_decode_config(base: DecodeConfig) -> DecodeConfig:
    if base.do_sample:
        return DecodeConfig(
            do_sample=True,
            temperature=max(0.7, float(base.temperature)),
            top_p=max(0.9, float(base.top_p)),
            num_beams=1,
        )
    return DecodeConfig(
        do_sample=False,
        temperature=float(base.temperature),
        top_p=float(base.top_p),
        num_beams=max(2, int(base.num_beams)),
    )


def generate_normalized_lines(
    model,
    tokenizer,
    *,
    prompts: list[str],
    contents: list[str],
    batch_size: int,
    max_input_length: int,
    max_new_tokens: int,
    decode: DecodeConfig,
    max_retries: int,
    group_order: dict[str, list[str]] | None,
    preserve_group_order: bool,
    snap_spans_to_source: bool,
    heuristic_group_fallback: bool,
    progress_cb: Callable[[int, int], None] | None = None,
    progress_every: int = 0,
) -> tuple[list[str], list[int]]:
    raw = generate_raw_texts(
        model,
        tokenizer,
        prompts,
        batch_size=batch_size,
        max_input_length=max_input_length,
        max_new_tokens=max_new_tokens,
        decode=decode,
        progress_cb=progress_cb,
        progress_every=progress_every,
    )
    out_lines, failed = normalize_raw_texts(
        raw,
        contents=contents,
        group_order=group_order,
        preserve_group_order=preserve_group_order,
        snap_spans_to_source=snap_spans_to_source,
        heuristic_group_fallback=heuristic_group_fallback,
    )

    retries = max(0, int(max_retries or 0))
    if retries <= 0:
        return out_lines, failed

    retry_decode = _retry_decode_config(decode)
    for _attempt in range(1, retries + 1):
        if not failed:
            break

        idxs = list(failed)
        retry_prompts = [prompts[i] for i in idxs]
        retry_contents = [contents[i] for i in idxs]
        raw_retry = generate_raw_texts(
            model,
            tokenizer,
            retry_prompts,
            batch_size=batch_size,
            max_input_length=max_input_length,
            max_new_tokens=max_new_tokens,
            decode=retry_decode,
        )
        normalized_retry, retry_failed_local = normalize_raw_texts(
            raw_retry,
            contents=retry_contents,
            group_order=group_order,
            preserve_group_order=preserve_group_order,
            snap_spans_to_source=snap_spans_to_source,
            heuristic_group_fallback=heuristic_group_fallback,
        )

        failed = []
        for local_i, global_i in enumerate(idxs):
            if local_i in retry_failed_local:
                failed.append(global_i)
                continue
            out_lines[global_i] = normalized_retry[local_i]

    return out_lines, failed
