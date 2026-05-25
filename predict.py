from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from qwen_toxic.data import build_prompt_text
from qwen_toxic.group_order import load_group_order
from qwen_toxic.inference import DecodeConfig, generate_normalized_lines
from qwen_toxic.io_utils import load_json_list, save_txt_lines


def _prepare_triton_autotune_cache_dir() -> None:
    try:
        triton_cache_dir = os.environ.get("TRITON_CACHE_DIR")
        if triton_cache_dir:
            Path(triton_cache_dir).expanduser().mkdir(parents=True, exist_ok=True)
            return
        (Path.home() / ".triton" / "autotune").mkdir(parents=True, exist_ok=True)
    except Exception:
        pass


def _sanitize_model_name_or_path(value: str) -> str:
    s = str(value or "").strip()
    if "\n" in s or "\r" in s:
        lines = [ln.strip() for ln in s.replace("\r", "\n").split("\n") if ln.strip()]
        if lines:
            s = lines[-1]

    marker = "to directory:"
    if marker in s:
        tail = s.split(marker, 1)[1].strip()
        if tail:
            s = tail
    return s


def _ensure_local_path_exists_if_pathlike(model_name_or_path: str) -> str:
    model_name_or_path = _sanitize_model_name_or_path(model_name_or_path)
    if not model_name_or_path:
        env = _sanitize_model_name_or_path(os.environ.get("MODEL_DIR", ""))
        if env:
            model_name_or_path = env
        else:
            raise ValueError(
                "Empty --model_name_or_path.\n"
                "You likely ran with --model_name_or_path \"$MODEL_DIR\" but MODEL_DIR is not set in this shell.\n"
                "Fix: export MODEL_DIR=/path/to/Qwen3-8B (must contain config.json), then re-run."
            )
    p = Path(model_name_or_path).expanduser()
    if model_name_or_path.startswith(("/", "./", "../", "~")):
        if not p.exists():
            raise FileNotFoundError(
                "Local model path does not exist: "
                f"{p}\n"
                "Please set --model_name_or_path to the directory returned by ModelScope "
                "snapshot_download(), or to a valid local model folder containing config.json."
            )
        return str(p)
    return model_name_or_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--adapter_path", type=str, default=None, help="LoRA adapter dir (optional).")
    p.add_argument("--input_json", type=str, required=True)
    p.add_argument("--output_txt", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_input_length", type=int, default=1024)
    p.add_argument("--max_new_tokens", type=int, default=128)

    p.add_argument(
        "--group_order_path",
        type=str,
        default=None,
        help="Path to group_order.json (optional). If not set, will auto-load from adapter_path/group_order.json.",
    )
    p.add_argument(
        "--snap_spans_to_source",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Snap Target/Argument spans back to substrings of the original input text (improves hard match).",
    )
    p.add_argument(
        "--preserve_group_order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Preserve the model's multi-label ordering in Targeted Group (recommended). Use --no-preserve_group_order to reorder.",
    )
    p.add_argument(
        "--heuristic_group_fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="If model outputs hate but misses group label, infer group by simple keyword heuristics.",
    )
    p.add_argument("--max_retries", type=int, default=1, help="Retry generation for malformed outputs.")

    p.add_argument("--do_sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--num_beams", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    _prepare_triton_autotune_cache_dir()

    args.model_name_or_path = _ensure_local_path_exists_if_pathlike(args.model_name_or_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    # Decoder-only models should use left padding for batched generation.
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else None
    model_kwargs = dict(
        trust_remote_code=True,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if torch_dtype is not None:
        model_kwargs["dtype"] = torch_dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    except TypeError as e:
        if "dtype" not in str(e):
            raise
        model_kwargs.pop("dtype", None)
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    if args.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter_path)
    model.eval()

    data = load_json_list(args.input_json)
    contents = [ex["content"] for ex in data]
    prompts = [build_prompt_text(tokenizer, c) for c in contents]

    group_order = None
    try:
        if args.group_order_path:
            group_order = load_group_order(args.group_order_path)
        elif args.adapter_path:
            p = Path(args.adapter_path) / "group_order.json"
            if p.exists():
                group_order = load_group_order(p)
    except Exception as e:
        print(f"[WARN] Failed to load group_order.json: {e}")
    decode = DecodeConfig(
        do_sample=bool(args.do_sample),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        num_beams=int(args.num_beams),
    )

    def _progress(done: int, total: int) -> None:
        print(f"{done}/{total}")

    out_lines, failed = generate_normalized_lines(
        model,
        tokenizer,
        prompts=prompts,
        contents=contents,
        batch_size=args.batch_size,
        max_input_length=args.max_input_length,
        max_new_tokens=args.max_new_tokens,
        decode=decode,
        max_retries=args.max_retries,
        group_order=group_order,
        preserve_group_order=args.preserve_group_order,
        snap_spans_to_source=args.snap_spans_to_source,
        heuristic_group_fallback=args.heuristic_group_fallback,
        progress_cb=_progress,
        progress_every=20,
    )
    if failed:
        print(f"[WARN] Still malformed after retries: {len(failed)}/{len(out_lines)}")

    save_txt_lines(out_lines, args.output_txt)
    print(f"Wrote {len(out_lines)} lines to: {Path(args.output_txt).resolve()}")


if __name__ == "__main__":
    main()
