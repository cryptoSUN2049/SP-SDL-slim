#!/usr/bin/env python3
"""Verify cryptographic SHA-256 integrity of frozen v3.1 baseline files (6/6) and benchmark summary."""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    root = pathlib.Path(__file__).resolve().parent.parent

    # 1. Verify FREEZE-v3.1.json (6/6 frozen core reference files)
    freeze_path = root / "receipts" / "FREEZE-v3.1.json"
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    freeze_ok = 0
    freeze_total = len(freeze["sha256"])
    for rel, expected in freeze["sha256"].items():
        p = root / rel
        if not p.exists():
            print(f"[FAIL] Missing frozen file: {rel}")
            return 1
        actual = sha256_file(p)
        if actual != expected:
            print(f"[FAIL] Hash mismatch for {rel}: expected {expected}, got {actual}")
            return 1
        freeze_ok += 1
    print(f"[PASS] FREEZE-v3.1.json: {freeze_ok}/{freeze_total} frozen reference SHA-256 hashes verified.")

    # 2. Verify structured BENCHMARK_SUMMARY.json
    summary_path = root / "receipts" / "BENCHMARK_SUMMARY.json"
    if not summary_path.exists():
        print("[FAIL] Missing receipts/BENCHMARK_SUMMARY.json")
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    required_keys = [
        "L1_high_dim_math_24seeds",
        "L2_official_zju3dv_control_zero_upstream_edits",
        "L3_vision_ssl_100ep_1line_swap",
        "L4_open_clean_room_libero40_25m",
    ]
    missing = [k for k in required_keys if k not in summary]
    if missing:
        print(f"[FAIL] BENCHMARK_SUMMARY.json missing keys: {missing}")
        return 1
    print(f"[PASS] BENCHMARK_SUMMARY.json: all 4 benchmark tiers (L1-L4) present (sha256={sha256_file(summary_path)[:16]}...).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
