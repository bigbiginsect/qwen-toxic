from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from qwen_toxic.data import build_prompt_text
from qwen_toxic.group_order import build_group_order, load_group_order, save_group_order
from qwen_toxic.inference import DecodeConfig, generate_normalized_lines
from qwen_toxic.io_utils import load_json_list
from qwen_toxic.metrics import score_outputs
from qwen_toxic.normalize import normalize_gold_output
from qwen_toxic.split import split_train_val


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
            raise ValueError("Empty --model_name_or_path. Please point to a local Qwen model folder.")
    p = Path(model_name_or_path).expanduser()
    if model_name_or_path.startswith(("/", "./", "../", "~")):
        if not p.exists():
            raise FileNotFoundError(f"Local model path does not exist: {p}")
        return str(p)
    return model_name_or_path


def _has_adapter_files(path: Path) -> bool:
    return (path / "adapter_config.json").exists() and (
        (path / "adapter_model.safetensors").exists() or (path / "adapter_model.bin").exists()
    )


def _copy_dir_files(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for p in src.iterdir():
        if p.is_file():
            shutil.copy2(p, dst / p.name)


def _materialize_adapter(best_adapter_path: Path, *, final_adapter_dir: Path, output_dir: Path) -> None:
    """Create a self-contained adapter folder for inference (tokenizer + best adapter weights)."""
    if final_adapter_dir.exists():
        _copy_dir_files(final_adapter_dir, output_dir)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    # Overwrite adapter weights/config from the selected checkpoint/adapter folder.
    for name in ["adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"]:
        src = best_adapter_path / name
        if src.exists():
            shutil.copy2(src, output_dir / name)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--run_dir", type=str, required=True, help="Training output dir (contains checkpoints/ and adapter/).")
    p.add_argument("--train_file", type=str, default="train.json")

    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--val_strategy", type=str, default="stratified", choices=["random", "stratified"])
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_input_length", type=int, default=1024)
    p.add_argument("--max_new_tokens", type=int, default=128)
    p.add_argument("--max_retries", type=int, default=1, help="Retry generation for malformed outputs (same as predict.py).")

    p.add_argument("--do_sample", action="store_true")
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--top_p", type=float, default=0.9)
    p.add_argument("--num_beams", type=int, default=1)

    p.add_argument("--soft_threshold", type=float, default=0.5)
    p.add_argument(
        "--select_metric",
        type=str,
        default="avg",
        choices=["avg", "hard", "soft"],
        help="Which metric to use when selecting the best checkpoint.",
    )
    p.add_argument("--snap_spans_to_source", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--snap_gold_spans_to_source",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Snap gold Target/Argument spans back to substrings of the original input (reduces label noise in val).",
    )
    p.add_argument("--preserve_group_order", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--heuristic_group_fallback", action=argparse.BooleanOptionalAction, default=True)

    p.add_argument("--group_order_path", type=str, default=None)
    p.add_argument("--output_adapter_dir", type=str, default=None, help="Where to write the best adapter folder.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    _prepare_triton_autotune_cache_dir()

    args.model_name_or_path = _ensure_local_path_exists_if_pathlike(args.model_name_or_path)
    run_dir = Path(args.run_dir)
    ckpt_root = run_dir / "checkpoints"
    final_adapter_dir = run_dir / "adapter"
    out_adapter_dir = Path(args.output_adapter_dir) if args.output_adapter_dir else (run_dir / "adapter_best")

    records = load_json_list(args.train_file)

    # Load split ids if available; otherwise rebuild split deterministically.
    val_records: list[dict] = []
    val_ids_path = run_dir / "val_ids.json"
    if val_ids_path.exists():
        val_ids = set(json.loads(val_ids_path.read_text(encoding="utf-8")))
        by_id = {ex.get("id"): ex for ex in records}
        # Keep order stable (by input file order).
        val_records = [by_id[ex.get("id")] for ex in records if ex.get("id") in val_ids]
    else:
        _train, val_records = split_train_val(
            records,
            val_ratio=args.val_ratio,
            seed=args.seed,
            strategy=args.val_strategy,
        )

    if not val_records:
        raise SystemExit("Empty val set. Please set --val_ratio>0 or provide run_dir/val_ids.json.")

    # Load (or build) group order prior used for normalization.
    group_order = None
    try:
        if args.group_order_path:
            group_order = load_group_order(args.group_order_path)
        else:
            p = run_dir / "group_order.json"
            if p.exists():
                group_order = load_group_order(p)
            elif final_adapter_dir.exists() and (final_adapter_dir / "group_order.json").exists():
                group_order = load_group_order(final_adapter_dir / "group_order.json")
    except Exception as e:
        print(f"[WARN] Failed to load group_order.json: {e}")
        group_order = None
    if group_order is None:
        group_order = build_group_order(records)

    contents = [ex["content"] for ex in val_records]
    gold_lines = [
        normalize_gold_output(
            ex.get("output"),
            source_text=contents[i],
            group_order=group_order,
            snap_spans_to_source=args.snap_gold_spans_to_source,
        )
        for i, ex in enumerate(val_records)
    ]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Now rebuild prompts with the actual tokenizer/chat template.
    prompts = [build_prompt_text(tokenizer, c) for c in contents]

    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else None
    model_kwargs = dict(trust_remote_code=True, device_map="auto" if torch.cuda.is_available() else None)
    if torch_dtype is not None:
        model_kwargs["dtype"] = torch_dtype
    try:
        base_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    except TypeError as e:
        if "dtype" not in str(e):
            raise
        model_kwargs.pop("dtype", None)
        if torch_dtype is not None:
            model_kwargs["torch_dtype"] = torch_dtype
        base_model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, **model_kwargs)
    base_model.eval()

    from peft import PeftModel

    candidates: list[tuple[str, Path]] = []
    if final_adapter_dir.exists() and _has_adapter_files(final_adapter_dir):
        candidates.append(("adapter", final_adapter_dir))
    if ckpt_root.exists():
        for p in sorted(ckpt_root.iterdir()):
            if p.is_dir() and p.name.startswith("checkpoint-") and _has_adapter_files(p):
                candidates.append((p.name, p))
    if not candidates:
        raise SystemExit(f"No adapter candidates found under: {run_dir}")

    decode = DecodeConfig(
        do_sample=bool(args.do_sample),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        num_beams=int(args.num_beams),
    )

    best = {"name": "", "path": "", "avg_f1": -1.0, "hard_f1": -1.0, "soft_f1": -1.0, "malformed": 10**9}
    peft_model = None

    for name, path in candidates:
        if peft_model is None:
            peft_model = PeftModel.from_pretrained(base_model, str(path), adapter_name=name)
        else:
            peft_model.load_adapter(str(path), adapter_name=name)
        peft_model.set_adapter(name)
        peft_model.eval()

        pred_lines, failed = generate_normalized_lines(
            peft_model,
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
        )
        hard, soft, avg = score_outputs(pred_lines=pred_lines, gold_lines=gold_lines, soft_threshold=args.soft_threshold)
        malformed_n = len(failed)
        print(
            f"[{name}] avg_f1={avg:.6f} hard_f1={hard.f1:.6f} soft_f1={soft.f1:.6f} malformed={malformed_n}"
        )

        metric_value = {"avg": avg, "hard": hard.f1, "soft": soft.f1}[args.select_metric]
        best_value = {"avg": best["avg_f1"], "hard": best["hard_f1"], "soft": best["soft_f1"]}[args.select_metric]

        # Primary: selected metric. Secondary: fewer malformed outputs. Tertiary: avg_f1.
        best_malformed = int(best.get("malformed", 10**9))
        if (metric_value > best_value) or (
            metric_value == best_value
            and (malformed_n < best_malformed or (malformed_n == best_malformed and avg > best["avg_f1"]))
        ):
            best = {
                "name": name,
                "path": str(path),
                "avg_f1": avg,
                "hard_f1": hard.f1,
                "soft_f1": soft.f1,
                "malformed": malformed_n,
            }

    print("[best]", best)

    out_adapter_dir.mkdir(parents=True, exist_ok=True)
    _materialize_adapter(Path(best["path"]), final_adapter_dir=final_adapter_dir, output_dir=out_adapter_dir)
    save_group_order(group_order, out_adapter_dir / "group_order.json")
    (run_dir / "best_by_f1.json").write_text(json.dumps(best, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote best adapter to: {out_adapter_dir.resolve()}")


if __name__ == "__main__":
    main()
