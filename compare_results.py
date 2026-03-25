#!/usr/bin/env python3
"""
Compare two Möbius benchmark result JSON files side by side.

Usage:
    python compare_results.py results_A.json results_B.json
"""

import json
import sys


def load(path):
    with open(path) as f:
        return json.load(f)


def index_benchmarks(data):
    idx = {}
    for b in data["benchmarks"]:
        key = (b["device"], b["format"], b.get("location", "generic"))
        idx[key] = b.get("gtransforms")
    return idx


def main():
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <results_A.json> <results_B.json>")
        sys.exit(1)

    a_data, b_data = load(sys.argv[1]), load(sys.argv[2])
    a_idx, b_idx = index_benchmarks(a_data), index_benchmarks(b_data)

    a_label = f"{a_data['platform']} ({a_data['hostname'][:20]})"
    b_label = f"{b_data['platform']} ({b_data['hostname'][:20]})"

    all_keys = sorted(set(a_idx) | set(b_idx))

    hdr = f"  {'Device':<6} {'Format':<24} {'Location':<12} {a_label:>14} {b_label:>14}  {'Ratio':>8}"
    print(hdr)
    print("  " + "─" * (len(hdr) - 2))

    for key in all_keys:
        dev, fmt, loc = key
        ga = a_idx.get(key)
        gb = b_idx.get(key)
        sa = f"{ga:,.3f}" if ga else "─"
        sb = f"{gb:,.3f}" if gb else "─"
        if ga and gb and gb > 0:
            ratio = f"{ga / gb:.2f}×"
        else:
            ratio = "—"
        print(f"  {dev:<6} {fmt:<24} {loc:<12} {sa:>14} {sb:>14}  {ratio:>8}")


if __name__ == "__main__":
    main()
