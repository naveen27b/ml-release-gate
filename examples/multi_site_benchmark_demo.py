"""Runnable entry point for the 3-candidate multi-site ml-release-gate demo."""

from pathlib import Path

from ml_release_gate.demo import run_demo

if __name__ == "__main__":
    results = run_demo(Path("demo_artifacts/lineage.db"), Path("demo_artifacts/cards"))
    for dec in results:
        print(f"[{dec.decision.value}] {dec.manifest.asset_version} ({dec.duration_ms:.1f} ms)")
        for g in dec.gate_results:
            print(f"   - {g.gate_name:26s}: {g.status.value:5s} | {g.summary}")
