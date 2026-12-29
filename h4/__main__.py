"""Select copied evidence from UTF-8 JSONL, preserving input order."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="New JSONL file, may contain sensitive text"
    )
    parser.add_argument("--directory", type=Path, default=Path("models"))
    parser.add_argument(
        "--encoder",
        type=Path,
        help="Separate directory containing the neural checkpoint manifest, tokenizer and safetensors",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    parser.add_argument(
        "--custom",
        action="store_true",
        help="Allow a locally retrained bundle without a release hash",
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if args.output.exists():
        parser.error("Output file already exists")
    import torch
    from .selector import Selector

    torch.set_num_threads(args.threads)
    selector = Selector(
        directory=args.directory, encoder=args.encoder, device=args.device, frozen=not args.custom
    )
    count = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with (
        args.input.open(encoding="utf-8-sig") as source,
        args.output.open("x", encoding="utf-8") as dest,
    ):
        for count, line in enumerate(source, 1):
            try:
                case = json.loads(line)
                action, route = selector.inspect(case)
                result = {"action": action, "route": route}
                if "key" in case:
                    result["key"] = case["key"]
                dest.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            except Exception as exc:
                raise ValueError(
                    f"Selection failed at input line {count}. Output is incomplete."
                ) from exc
    print(f"Wrote {count} decisions to {args.output}")


if __name__ == "__main__":
    main()
