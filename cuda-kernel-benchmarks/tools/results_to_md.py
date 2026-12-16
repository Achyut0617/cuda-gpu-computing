#!/usr/bin/env python3
"""Turn the output of `make run` (results/*.txt) into the README results table.

    make run && python3 tools/results_to_md.py            # prints the table
    python3 tools/results_to_md.py --dir some/other/results

Each benchmark prints a "GPU: ..." line and rows like
    "  v3 grid-stride + shuffle       0.412 ms   325.6 GB/s    PASS"
which this script collects, in the order reduction, matmul, softmax.
"""
import argparse
import pathlib
import re
import sys

ROW = re.compile(
    r"^\s{2}(?P<name>.+?)\s+(?P<ms>[\d.]+) ms\s+(?P<rate>[\d.]+) (?P<unit>\S+)\s+(?P<status>PASS|FAIL)\s*$"
)
ORDER = ["reduction", "matmul", "softmax"]


def parse(text: str) -> tuple[str | None, list[dict]]:
    gpu, rows = None, []
    for line in text.splitlines():
        if line.startswith("GPU: "):
            gpu = line[len("GPU: "):].strip()
        elif m := ROW.match(line):
            rows.append(m.groupdict())
    return gpu, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default="results", help="folder with <benchmark>.txt files")
    args = ap.parse_args()
    folder = pathlib.Path(args.dir)

    gpu, lines = None, []
    for bench in ORDER:
        path = folder / f"{bench}.txt"
        if not path.exists():
            print(f"warning: {path} not found, skipped", file=sys.stderr)
            continue
        g, rows = parse(path.read_text())
        gpu = gpu or g
        for r in rows:
            status = "" if r["status"] == "PASS" else " **FAIL**"
            lines.append(f"| {bench} | {r['name']}{status} | {float(r['ms']):.3f} | "
                         f"{float(r['rate']):.1f} {r['unit']} |")
    if not lines:
        print("no results found; run `make run` first", file=sys.stderr)
        return 1
    print(f"Measured on: {gpu or 'unknown GPU'}\n")
    print("| Kernel | Version | Time (ms) | Throughput |")
    print("|---|---|---|---|")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
