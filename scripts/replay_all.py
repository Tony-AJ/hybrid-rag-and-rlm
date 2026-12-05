"""Offline reproduction of Phase 3: no model calls.

  python scripts/replay_all.py              every experiment's validate phase, then the manifest check
  python scripts/replay_all.py --replay     also the replay and report phases
  python scripts/replay_all.py --only r3 r4 a subset

Validate phases run first, for all experiments, because later experiments hash
earlier experiments' result files and a replay rewrites them.

With --replay, each rewritten file is compared with its committed copy after
removing volatile fields: timestamps, the git revision, measured latencies,
input-hash metadata whose form depends on the checkout's line endings, and
relver's hash-order-dependent claim trace (see stable()). Any other
difference is a reproduction failure. The committed copies are then restored, so
the working tree ends as it started.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

# (tag, runner module, offline phases run with --replay, in order)
EXPERIMENTS = [
    ("r1", "robustness_r1", []),
    ("r1prime", "robustness_r1_prime", ["replay", "report"]),
    ("r2", "robustness_r2", ["replay-gate", "report"]),
    ("r2p", "robustness_r2_prime", ["replay", "report"]),
    ("r2pb", "robustness_r2_prime_b", ["replay", "report"]),
    ("r3", "robustness_r3", ["replay", "report"]),
    ("r4", "robustness_r4", ["replay", "report"]),
    ("r5", "completeness_r5", ["report"]),
    ("r6", "integrated_r6", ["replay", "report"]),
    ("r7", "closure_r7", ["offline", "report"]),
    ("r8", "closure_r8", ["report"]),
]

VOLATILE_KEY = re.compile(
    r"latency|^ms$|^recorded_at$|^git_revision$|^generated_at$|preregistration_sha256$|dataset_sha256$"
)


def run(args: list[str]) -> bool:
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    started = time.perf_counter()
    result = subprocess.run(
        [sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    ok = result.returncode == 0
    print(f"  {'ok  ' if ok else 'FAIL'} {' '.join(args)} ({time.perf_counter() - started:.0f}s)")
    if not ok:
        lines = [
            line for line in (result.stdout + result.stderr).splitlines() if line.strip() and "telemetry" not in line
        ]
        for line in [entry for entry in lines if entry.startswith(("FAILED", "Traceback"))] + lines[-3:]:
            print(f"       {line}")
    return ok


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", check=True).stdout


def stable(value: Any) -> Any:
    """Drop volatile fields.

    - An `observed` value is volatile when its hypothesis is about latency.
    - relver-1.0's claim-level trace is volatile. When a fact is witnessed both ways
      (MP-117 maintains PS-19 / PS-19 maintained_by MP-117), the direction and witness
      it records follow Python's set order, which PYTHONHASHSEED randomises. The
      trace is `claims`, `claims_scored`, entity `path` and `path_nodes`, and R2' `by_relation` counts,
      which are derived from claim direction. Decisions, final answers, entity
      verdicts and every outcome total stay compared.
    """
    if isinstance(value, dict):
        about_latency = "latency" in str(value.get("text", "")).lower()
        is_verification = "verifier_version" in value
        return {
            key: stable(item)
            for key, item in value.items()
            if not VOLATILE_KEY.search(key)
            and not (key == "observed" and about_latency)
            and key not in ("claims_scored", "path", "path_nodes", "by_relation")
            and not (is_verification and key == "claims")
        }
    if isinstance(value, list):
        return [stable(item) for item in value]
    return value


def compare_and_restore() -> list[str]:
    changed = [
        line[3:]
        for line in git("status", "--porcelain").splitlines()
        if line.startswith(" M ") and line[3:].endswith(".json")
    ]
    differing = []
    for path in changed:
        committed = json.loads(git("show", f"HEAD:{path}"))
        replayed = json.loads((ROOT / path).read_text(encoding="utf-8"))
        same = stable(committed) == stable(replayed)
        print(f"  {'same' if same else 'DIFF'} {path}")
        if not same:
            differing.append(path)
    if changed:
        subprocess.run(["git", "checkout", "--", *changed], cwd=ROOT, check=True)
    return differing


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replay", action="store_true", help="also run replay and report phases")
    parser.add_argument("--only", nargs="*", help="experiment tags to run (default: all)")
    args = parser.parse_args()
    selected = [e for e in EXPERIMENTS if not args.only or e[0] in args.only]

    dirty = [
        line for line in git("status", "--porcelain").splitlines() if line.startswith(" M ") and line.endswith(".json")
    ]
    if args.replay and dirty:
        print("refusing --replay: tracked result files already modified:\n  " + "\n  ".join(dirty))
        return 2

    failures = []
    for tag, module, _ in selected:
        print(f"[{tag}] validate")
        if not run(["-m", f"experiments.{module}", "--phase", "validate"]):
            failures.append(f"{tag}:validate")

    if args.replay:
        for tag, module, offline in selected:
            if not offline:
                continue
            print(f"[{tag}] replay")
            for phase in offline:
                if not run(["-m", f"experiments.{module}", "--phase", phase]):
                    failures.append(f"{tag}:{phase}")
                    break
            failures += [f"{tag}:differs:{path}" for path in compare_and_restore()]

    print("[manifest]")
    if not run(["scripts/make_manifest.py", "--check"]):
        failures.append("manifest")

    print("\n" + ("all steps passed" if not failures else "failed: " + ", ".join(failures)))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
