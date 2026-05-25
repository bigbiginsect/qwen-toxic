from __future__ import annotations

import argparse
from pathlib import Path

from qwen_toxic.normalize import normalize_output


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input_txt", type=str, required=True, help="Possibly messy model output text.")
    p.add_argument("--output_txt", type=str, required=True, help="Repaired submission file (one line per sample).")
    p.add_argument("--expected_lines", type=int, default=2000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_lines = Path(args.input_txt).read_text(encoding="utf-8", errors="replace").splitlines()

    # Heuristic: in this competition, each sample output must end with exactly one `[END]`.
    end_lines = [ln for ln in raw_lines if "[END]" in ln]
    repaired = [normalize_output(ln) for ln in end_lines]

    Path(args.output_txt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_txt).write_text("\n".join(repaired) + "\n", encoding="utf-8")

    if args.expected_lines and len(repaired) != args.expected_lines:
        raise SystemExit(
            f"Repaired lines = {len(repaired)} != expected_lines = {args.expected_lines}. "
            "Please inspect the input file; it may contain missing/extra `[END]` markers."
        )

    print(f"Wrote {len(repaired)} lines to {args.output_txt}")


if __name__ == "__main__":
    main()

