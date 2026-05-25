from __future__ import annotations

import argparse
from pathlib import Path

from qwen_toxic.io_utils import load_json_list
from qwen_toxic.group_order import load_group_order
from qwen_toxic.metrics import score_outputs
from qwen_toxic.normalize import normalize_gold_output, normalize_output


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--gold_json", type=str, required=True, help="JSON list with 'output' field.")
    p.add_argument("--pred_txt", type=str, required=True, help="One prediction per line.")
    p.add_argument("--soft_threshold", type=float, default=0.5)
    p.add_argument("--normalize_pred", action="store_true", help="Normalize prediction lines before scoring.")
    p.add_argument(
        "--normalize_gold",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Normalize gold lines before scoring (fix known typos like 'Sexis' in train.json).",
    )
    p.add_argument(
        "--snap_gold_spans_to_source",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Snap gold Target/Argument spans back to substrings of the original input (helps reduce label noise).",
    )
    p.add_argument(
        "--group_order_path",
        type=str,
        default=None,
        help="Optional group_order.json to canonicalize multi-label ordering consistently.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    group_order = None
    if args.group_order_path:
        try:
            group_order = load_group_order(args.group_order_path)
        except Exception as e:
            raise SystemExit(f"Failed to load --group_order_path: {e}") from e

    gold = load_json_list(args.gold_json)
    gold_lines = [ex["output"] for ex in gold]
    if args.normalize_gold:
        gold_lines = [
            normalize_gold_output(
                ex.get("output"),
                source_text=ex.get("content"),
                group_order=group_order,
                snap_spans_to_source=args.snap_gold_spans_to_source,
            )
            for ex in gold
        ]

    pred_lines = Path(args.pred_txt).read_text(encoding="utf-8").splitlines()
    if args.normalize_pred:
        pred_lines = [normalize_output(x, group_order=group_order) for x in pred_lines]

    hard, soft, avg = score_outputs(pred_lines=pred_lines, gold_lines=gold_lines, soft_threshold=args.soft_threshold)

    print("Hard  F1:", hard.f1, "P:", hard.precision, "R:", hard.recall, "TP:", hard.tp)
    print("Soft  F1:", soft.f1, "P:", soft.precision, "R:", soft.recall, "TP:", soft.tp)
    print("Avg   F1:", avg)


if __name__ == "__main__":
    main()
