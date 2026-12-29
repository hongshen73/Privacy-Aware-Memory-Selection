import argparse
from collections import Counter
from .build import generate, save
from .base import digest


def main():
    if not __debug__:
        raise RuntimeError("Run Python without -O to enable protocol checks")
    parser = argparse.ArgumentParser(description="Reconstruct H4 cases from local inputs")
    parser.add_argument("command", choices=["generate"])
    parser.add_argument("--split", required=True, choices=["ext87", "gen103"])
    parser.add_argument("--top", help="TOP-Bench-v3 directory")
    parser.add_argument("--shop", help="Local MemoryArena retrieval snapshots, JSONL")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    cases = generate(args.split, args.top, args.shop)
    save(args.out, cases)
    print(args.split, len(cases), dict(Counter(c["panel"] for c in cases)), digest(cases))


if __name__ == "__main__":
    main()
