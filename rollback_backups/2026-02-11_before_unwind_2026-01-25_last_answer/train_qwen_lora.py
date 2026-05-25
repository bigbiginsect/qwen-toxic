from __future__ import annotations

import argparse
import json
import os
import inspect
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, set_seed

from qwen_toxic.data import DataCollatorForCausalLM, QuadSFTDataset
from qwen_toxic.group_order import build_group_order, save_group_order
from qwen_toxic.io_utils import load_json_list
from qwen_toxic.metrics import parse_output_to_quads
from qwen_toxic.normalize import normalize_gold_output
from qwen_toxic.split import split_train_val


def _prepare_triton_autotune_cache_dir() -> None:
    # Some environments print: `df: ~/.triton/autotune: No such file or directory`
    # when Triton checks free space. Pre-create the folder to silence the warning.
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

    # If someone accidentally captured ModelScope log lines, try to recover the directory.
    marker = "to directory:"
    if marker in s:
        tail = s.split(marker, 1)[1].strip()
        if tail:
            s = tail
    return s


def _ensure_local_path_exists_if_pathlike(model_name_or_path: str) -> str:
    # If user passes an absolute/relative filesystem path, transformers will treat
    # non-existing paths as hub IDs and raise a confusing HFValidationError.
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


def _filter_training_args_kwargs(kwargs: dict) -> dict:
    sig = inspect.signature(TrainingArguments.__init__)
    allowed = set(sig.parameters.keys())
    allowed.discard("self")

    # transformers v5+ uses `eval_strategy` instead of `evaluation_strategy`.
    if "eval_strategy" in allowed and "evaluation_strategy" in kwargs and "eval_strategy" not in kwargs:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")

    return {k: v for k, v in kwargs.items() if k in allowed}


def _auto_mixed_precision_flags(args: argparse.Namespace) -> tuple[bool, bool]:
    # Priority: user override > auto-detect
    if args.bf16 and args.fp16:
        raise ValueError("Choose only one of --bf16 / --fp16")
    if args.bf16:
        return True, False
    if args.fp16:
        return False, True
    if not torch.cuda.is_available():
        return False, False
    major, _minor = torch.cuda.get_device_capability()
    # Ampere+ supports bf16.
    if major >= 8:
        return True, False
    return False, True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", type=str, required=True)
    p.add_argument("--train_file", type=str, default="train.json")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--max_length", type=int, default=1024)
    p.add_argument("--val_ratio", type=float, default=0.05)
    p.add_argument("--val_strategy", type=str, default="stratified", choices=["random", "stratified"])
    p.add_argument("--seed", type=int, default=42)

    # Data cleaning / priors
    p.add_argument(
        "--clean_gold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Canonicalize gold outputs (fix typos like 'Sexis', normalize multi-label order) before training.",
    )
    p.add_argument(
        "--snap_gold_spans_to_source",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When cleaning gold, snap Target/Argument spans back to substrings of the original input (helps hard match).",
    )
    p.add_argument(
        "--save_group_order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save multi-label ordering prior to output_dir (and adapter dir) for inference-time normalization.",
    )

    # LoRA / QLoRA
    p.add_argument("--use_4bit", action="store_true", help="Enable QLoRA (bitsandbytes 4-bit).")
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )

    # Best checkpoint selection (requires val_ratio > 0)
    p.add_argument("--save_best_model", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--metric_for_best_model", type=str, default="eval_loss")
    p.add_argument("--greater_is_better", action=argparse.BooleanOptionalAction, default=False)

    # Train hyperparams
    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=16)
    p.add_argument("--gradient_checkpointing", action="store_true")
    p.add_argument("--dataloader_num_workers", type=int, default=2)

    # Logging / saving
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--save_total_limit", type=int, default=3)
    p.add_argument("--report_to", type=str, default="none")

    # Optional reweighting (helps rare multi-quad + hate cases)
    p.add_argument(
        "--use_weighted_sampling",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use a WeightedRandomSampler to upsample hate / multi-quad samples (helps recall; may hurt calibration).",
    )
    p.add_argument("--ws_hate_boost", type=float, default=1.0, help="Weight multiplier for samples with any hate quad.")
    p.add_argument(
        "--ws_multiquad_boost",
        type=float,
        default=1.0,
        help="Weight multiplier per extra quad: weight *= ws_multiquad_boost ** (n_quads-1).",
    )

    # Precision
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--fp16", action="store_true")

    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    _prepare_triton_autotune_cache_dir()

    bf16, fp16 = _auto_mixed_precision_flags(args)

    args.model_name_or_path = _ensure_local_path_exists_if_pathlike(args.model_name_or_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.use_4bit:
        from transformers import BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

        compute_dtype = torch.bfloat16 if bf16 else torch.float16
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=True,
            quantization_config=bnb_config,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.gradient_checkpointing)
    else:
        from peft import LoraConfig, get_peft_model

        torch_dtype = torch.bfloat16 if bf16 else (torch.float16 if fp16 else None)
        model_kwargs = dict(trust_remote_code=True)
        if torch_dtype is not None:
            # transformers v5+ prefers `dtype` over `torch_dtype`.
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

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
        # For some models, this is needed for gradient checkpointing + LoRA.
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    target_modules = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    records = load_json_list(args.train_file)

    # Build a label ordering prior from the (raw) training set and optionally clean gold strings.
    group_order = build_group_order(records)
    if args.clean_gold:
        for ex in records:
            ex["output"] = normalize_gold_output(
                ex.get("output"),
                source_text=ex.get("content"),
                group_order=group_order,
                snap_spans_to_source=args.snap_gold_spans_to_source,
            )

    if args.save_group_order:
        save_group_order(group_order, run_dir / "group_order.json")

    train_records, val_records = split_train_val(
        records,
        val_ratio=args.val_ratio,
        seed=args.seed,
        strategy=args.val_strategy,
    )

    # Persist split ids for reproducible local validation / checkpoint selection.
    try:
        train_ids = [ex["id"] for ex in train_records if "id" in ex]
        val_ids = [ex["id"] for ex in val_records if "id" in ex]
        (run_dir / "train_ids.json").write_text(json.dumps(train_ids, ensure_ascii=False) + "\n", encoding="utf-8")
        (run_dir / "val_ids.json").write_text(json.dumps(val_ids, ensure_ascii=False) + "\n", encoding="utf-8")
    except Exception:
        pass

    train_ds = QuadSFTDataset(train_records, tokenizer=tokenizer, max_length=args.max_length)
    eval_ds = QuadSFTDataset(val_records, tokenizer=tokenizer, max_length=args.max_length) if val_records else None
    collator = DataCollatorForCausalLM(tokenizer=tokenizer)

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = run_dir / "adapter"

    optim = "paged_adamw_8bit" if args.use_4bit else "adamw_torch"
    training_args_kwargs = dict(
        output_dir=str(ckpt_dir),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        dataloader_num_workers=args.dataloader_num_workers,
        bf16=bf16,
        fp16=fp16,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to=args.report_to,
        evaluation_strategy="steps" if eval_ds is not None else "no",
        eval_steps=args.save_steps if eval_ds is not None else None,
        load_best_model_at_end=bool(args.save_best_model and eval_ds is not None),
        metric_for_best_model=args.metric_for_best_model,
        greater_is_better=args.greater_is_better,
        optim=optim,
        lr_scheduler_type="cosine",
        remove_unused_columns=False,
    )
    training_args = TrainingArguments(**_filter_training_args_kwargs(training_args_kwargs))

    sample_weights = None
    if args.use_weighted_sampling and train_records:
        weights: list[float] = []
        hate_boost = max(0.0, float(args.ws_hate_boost))
        multiquad_boost = max(0.0, float(args.ws_multiquad_boost))
        for ex in train_records:
            quads = parse_output_to_quads(ex.get("output") or "")
            n_quads = max(1, len(quads))
            has_hate = any(q[3] == "hate" for q in quads)
            w = 1.0
            if has_hate and hate_boost > 0:
                w *= hate_boost
            if n_quads > 1 and multiquad_boost > 0:
                w *= multiquad_boost ** (n_quads - 1)
            weights.append(float(w))
        if any(w != 1.0 for w in weights):
            sample_weights = weights

    class _WeightedTrainer(Trainer):
        def __init__(self, *t_args, sample_weights=None, **t_kwargs):
            super().__init__(*t_args, **t_kwargs)
            self._sample_weights = sample_weights

        def get_train_dataloader(self):
            if not self._sample_weights:
                return super().get_train_dataloader()
            from torch.utils.data import DataLoader, WeightedRandomSampler

            sampler = WeightedRandomSampler(self._sample_weights, num_samples=len(self._sample_weights), replacement=True)
            return DataLoader(
                self.train_dataset,
                batch_size=self._train_batch_size,
                sampler=sampler,
                collate_fn=self.data_collator,
                num_workers=self.args.dataloader_num_workers,
                pin_memory=self.args.dataloader_pin_memory,
                drop_last=self.args.dataloader_drop_last,
            )

    trainer = _WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        sample_weights=sample_weights,
    )
    trainer.train()

    best_ckpt = getattr(trainer.state, "best_model_checkpoint", None)
    (run_dir / "best_checkpoint.txt").write_text((best_ckpt or "") + "\n", encoding="utf-8")

    # Save a clean adapter folder for inference. If load_best_model_at_end=True, the in-memory
    # model is already best. Otherwise, we still save the final weights here.
    if hasattr(trainer, "_load_best_model") and best_ckpt:
        try:
            trainer._load_best_model()
        except Exception:
            pass

    trainer.save_model(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    if args.save_group_order:
        save_group_order(group_order, adapter_dir / "group_order.json")

    print(f"Run dir:        {run_dir.resolve()}")
    print(f"Adapter dir:     {adapter_dir.resolve()}")
    print(f"Checkpoints dir: {ckpt_dir.resolve()}")
    if best_ckpt:
        print(f"Best checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()
