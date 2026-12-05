"""Build or check results_manifest.json: hashes of every Phase 1-3 research artefact.

Each entry records:
  sha256      hash of the file bytes in this working copy, the form every write-up cites
  lf_sha256   hash with CRLF folded to LF (stable across git line-ending settings)
  git_blob    git's object id of the committed content
  commit      last commit that changed the file

Usage:
  python scripts/make_manifest.py           write results_manifest.json
  python scripts/make_manifest.py --check   verify the working copy against it (no writes)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "results_manifest.json"
MANIFEST_VERSION = "manifest-1.0"

# Experiment tag by file name, first match wins.
EXPERIMENTS = [
    ("r8", r"(^experiment_r8_|PREREGISTRATION_R8|closure_r8|id_retrieval_v11|conflict_v2)"),
    (
        "r7",
        r"(^experiment_r7_|PREREGISTRATION_R7|closure_r7|build_r7|r7c_|relation_verifier_v11|relation_schema_v11|ambiguity|conflict|id_retrieval)",
    ),
    ("r6", r"(^experiment_r6_|PREREGISTRATION_R6|integrated_r6)"),
    ("r5", r"(^experiment_r5_|PREREGISTRATION_R5|completeness)"),
    ("r4", r"(^experiment_r4_|PREREGISTRATION_R4|robustness_r4|robustness_scoring_r4|northvale)"),
    (
        "r3",
        r"(^experiment_r3_|PREREGISTRATION_R3|robustness_r3|robustness_scoring_r3|retrieval_degradation|build_r3|retrieval_failures)",
    ),
    ("r2pb", r"(^experiment_r2pb_|PREREGISTRATION_R2_PRIME_B|robustness_r2_prime_b|relation_verification_b)"),
    (
        "r2p",
        r"(^experiment_r2p_|PREREGISTRATION_R2_PRIME|robustness_r2_prime|robustness_scoring_r2p|relation_verifier|relation_verification|relation_schema)",
    ),
    (
        "r2",
        r"(^experiment_robustness_r2_|PREREGISTRATION_R2|robustness_r2|robustness_scoring_r2|graph_corruption|incorrect_edges)",
    ),
    ("r1prime", r"(^experiment_r1prime_|PREREGISTRATION_R1_PRIME|robustness_r1_prime|loop_evidence)"),
    ("r1", r"(^experiment_robustness_r1_|robustness_r1|robustness_scoring\.py|missing_evidence)"),
    ("phase2", r"(^experiment_architecture_|architecture_benchmark)"),
    ("phase1", r"(fusion_ablation|frozen_retrieval_config|freeze_retrieval_config|^benchmark|hybrid_retrieval)"),
    ("phase0", r"(^experiment_rlm_|^exp_|rlm/loop\.py|rlm/evaluate\.py|rlm/providers\.py)"),
    ("corpus", r"^benchmark_corpora/"),
]


def role(path: str) -> str:
    name = Path(path).name
    if name.startswith("PREREGISTRATION"):
        return "preregistration"
    if name.endswith(".py"):
        return "source"
    if path.startswith("benchmark_corpora/"):
        return "dataset"
    if "_frozen" in name or name == "experiment_frozen_retrieval_config.json":
        return "frozen_result"
    if "_freeze" in name:
        return "freeze_record"
    if "_cache_" in name:
        return "cache"
    return "result"


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    keep = []
    for path in out.splitlines():
        if is_research_artefact(path):
            keep.append(path)
    return sorted(keep)


def is_research_artefact(path: str) -> bool:
    if "/" not in path and re.match(r"^(experiment_.*|exp_.*|benchmark_.*)\.json$|^PREREGISTRATION.*\.md$", path):
        return True  # root-level results and preregistrations
    if path.startswith("benchmark_corpora/") and path.endswith((".json", ".py")):
        return True  # corpora, datasets, schemas and their generators
    if re.match(r"^(experiments|rlm)/[^/]+\.py$", path) and not path.endswith("__init__.py"):
        return True  # runners, scorers and checks
    return path in ("benchmark.py", "hybrid_retrieval.py")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def describe(path: str) -> dict:
    data = (ROOT / path).read_bytes()
    tag = next((name for name, pattern in EXPERIMENTS if re.search(pattern, path)), "other")
    return {
        "path": path,
        "experiment": tag,
        "role": role(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "lf_sha256": hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest(),
        "git_blob": git("rev-parse", f"HEAD:{path}"),
        "commit": git("log", "-1", "--format=%h", "--", path),
    }


def build() -> dict:
    entries = [describe(path) for path in tracked_files()]
    return {
        "manifest_version": MANIFEST_VERSION,
        "head_at_build": git("rev-parse", "--short", "HEAD"),
        "model": {
            "provider": "groq",
            "model": "openai/gpt-oss-120b",
            "temperature": 0,
            "max_tokens": 512,
            "reasoning_effort": "low",
        },
        "counts": {r: sum(e["role"] == r for e in entries) for r in sorted({e["role"] for e in entries})},
        "files": entries,
    }


def check() -> int:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    bad = 0
    for entry in manifest["files"]:
        path = ROOT / entry["path"]
        if not path.exists():
            print(f"MISSING  {entry['path']}")
            bad += 1
            continue
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() == entry["sha256"]:
            continue
        if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() == entry["lf_sha256"]:
            print(f"EOL-ONLY {entry['path']} (content matches; line endings differ)")
            continue
        print(f"CHANGED  {entry['path']}")
        bad += 1
    frozen = sum(e["role"] == "frozen_result" for e in manifest["files"])
    print(f"{len(manifest['files'])} files checked ({frozen} frozen results); {bad} mismatches")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="verify against results_manifest.json; write nothing")
    args = parser.parse_args()
    if args.check:
        return check()
    payload = build()
    MANIFEST.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    print(f"wrote {MANIFEST.name}: {len(payload['files'])} files {payload['counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
