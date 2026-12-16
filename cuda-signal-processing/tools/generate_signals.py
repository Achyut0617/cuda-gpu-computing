#!/usr/bin/env python3
"""Generate the test dataset: noisy multi-tone signals, one CSV per signal.

Each signal is the sum of 2-4 sine waves with random frequency, amplitude and
phase, plus Gaussian noise. Values are written one per line, the format that
src/main.cu reads. Uses only the standard library, and a fixed seed, so every
machine gets the same files.

    python3 tools/generate_signals.py                    # 500 x 10,000 -> data/input
    python3 tools/generate_signals.py --signals 20 --samples 1000 --out /tmp/sig
"""
import argparse
import math
import os
import random


def make_signal(rng: random.Random, samples: int, noise: float) -> list[float]:
    tones = [
        (rng.uniform(0.1, 1.0), rng.uniform(1.0, 60.0), rng.uniform(0.0, 2 * math.pi))
        for _ in range(rng.randint(2, 4))
    ]
    out = []
    for i in range(samples):
        t = i / samples
        v = sum(a * math.sin(2 * math.pi * f * t + p) for a, f, p in tones)
        out.append(v + rng.gauss(0.0, noise))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--signals", type=int, default=500)
    ap.add_argument("--samples", type=int, default=10_000)
    ap.add_argument("--noise", type=float, default=0.1, help="noise standard deviation")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/input")
    args = ap.parse_args()
    if args.signals <= 0 or args.samples <= 0:
        ap.error("--signals and --samples must be positive")

    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)
    width = len(str(args.signals - 1))
    for s in range(args.signals):
        values = make_signal(rng, args.samples, args.noise)
        path = os.path.join(args.out, f"signal_{s:0{width}d}.csv")
        with open(path, "w") as f:
            f.write("\n".join(f"{v:.6e}" for v in values))
            f.write("\n")
    print(f"wrote {args.signals} signals x {args.samples} samples to {args.out}/")


if __name__ == "__main__":
    main()
