from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import Dataset

from .prompts import SYSTEM_PROMPT, build_user_prompt


def _has_chat_template(tokenizer: Any) -> bool:
    return callable(getattr(tokenizer, "apply_chat_template", None))


def build_prompt_text(tokenizer: Any, content: str) -> str:
    """Build the *prompt* (no assistant content) text for generation."""
    if _has_chat_template(tokenizer):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(content)},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"{SYSTEM_PROMPT}\n\n{build_user_prompt(content)}\n"


def tokenize_sft_example(
    tokenizer: Any,
    content: str,
    output: str,
    max_length: int,
) -> dict[str, list[int]]:
    """Tokenize one supervised example and mask prompt tokens in labels."""
    if _has_chat_template(tokenizer):
        prompt_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(content)},
        ]
        full_messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(content)},
            {"role": "assistant", "content": output},
        ]

        prompt_ids = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=True,
            add_generation_prompt=True,
        )
        full_ids = tokenizer.apply_chat_template(
            full_messages,
            tokenize=True,
            add_generation_prompt=False,
        )
        if len(full_ids) < len(prompt_ids) or full_ids[: len(prompt_ids)] != prompt_ids:
            # Fallback: build as text concatenation if template tokenization is not prefix-stable.
            prompt_text = build_prompt_text(tokenizer, content)
            full_text = prompt_text + output
            prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
            full_ids = tokenizer(full_text, add_special_tokens=False).input_ids
    else:
        prompt_text = build_prompt_text(tokenizer, content)
        full_text = prompt_text + output
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False).input_ids
        full_ids = tokenizer(full_text, add_special_tokens=False).input_ids

    # Ensure EOS at end for stability.
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None and (not full_ids or full_ids[-1] != eos_id):
        full_ids = full_ids + [eos_id]

    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]

    # Truncate from the left (keep the most recent tokens) while keeping label alignment.
    if len(full_ids) > max_length:
        full_ids = full_ids[-max_length:]
        labels = labels[-max_length:]

    attention_mask = [1] * len(full_ids)
    return {"input_ids": full_ids, "attention_mask": attention_mask, "labels": labels}


class QuadSFTDataset(Dataset):
    def __init__(
        self,
        records: list[dict[str, Any]],
        tokenizer: Any,
        max_length: int,
    ) -> None:
        self.records = records
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:  # noqa: D401
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        ex = self.records[idx]
        return tokenize_sft_example(
            tokenizer=self.tokenizer,
            content=ex["content"],
            output=ex["output"],
            max_length=self.max_length,
        )


@dataclass
class DataCollatorForCausalLM:
    tokenizer: Any
    pad_to_multiple_of: int | None = 8

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            # Most causal LMs don't define pad; use EOS as pad.
            pad_id = getattr(self.tokenizer, "eos_token_id", 0) or 0

        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1) // m) * m

        batch_input_ids = []
        batch_attention_mask = []
        batch_labels = []
        for f in features:
            cur_len = len(f["input_ids"])
            pad_len = max_len - cur_len
            batch_input_ids.append(f["input_ids"] + [pad_id] * pad_len)
            batch_attention_mask.append(f["attention_mask"] + [0] * pad_len)
            batch_labels.append(f["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }

