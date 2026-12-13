"""Command-line interface for ml-release-gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from ml_release_gate.lineage import LineageLedger


def _cmd_demo(args: argparse.Namespace) -> int:
    # Import demo runner lazily so core package stays lightweight
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from examples.multi_site_benchmark_demo import run_demo

    decisions = run_demo(args.ledger_path, args.out_dir)
    for dec in decisions:
        print(f"[{dec.decision.value}] {dec.manifest.asset_name}@{dec.manifest.asset_version} (run_id={dec.run_id}, {dec.duration_ms:.1f} ms)")
        for g in dec.gate_results:
            print(f"  - {g.gate_name:25s}: {g.status.value:5s} | {g.summary}")
    print(f"\nAudit cards written to: {args.out_dir}")
    print(f"Lineage ledger updated: {args.ledger_path}")
    return 0


def _cmd_history(args: argparse.Namespace) -> int:
    ledger = LineageLedger(args.ledger_path)
    rows = ledger.list_runs(asset_name=args.asset_name, limit=args.limit)
    if not rows:
        print("No release runs recorded in ledger.")
        return 0
    print(f"{'SEQ':>3s}  {'DECISION':8s}  {'VERSION':24s}  {'TIMESTAMP_UTC':20s}  {'RUN_ID'}")
    for r in rows:
        print(
            f"{r['seq_id']:3d}  {r['decision']:8s}  {r['asset_version'][:24]:24s}  "
            f"{r['timestamp_utc']:20s}  {r['run_id']}"
        )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    ledger = LineageLedger(args.ledger_path)
    data = ledger.get_run(args.run_id)
    if data is None:
        print(f"Run ID not found: {args.run_id}", file=sys.stderr)
        return 1
    print(json.dumps(data, indent=2))
    return 0


def _cmd_verify_ledger(args: argparse.Namespace) -> int:
    ledger = LineageLedger(args.ledger_path)
    ok, count, msg = ledger.verify_chain()
    print(f"[{'OK' if ok else 'TAMPERED'}] {msg} (entries={count})")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ml-release-gate",
        description="Automated ML asset lineage, leakage, drift, slice-regression, and deferral release gates.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run the 3-candidate multi-site benchmark demo.")
    p_demo.add_argument("--ledger-path", type=Path, default=Path("demo_artifacts/lineage.db"))
    p_demo.add_argument("--out-dir", type=Path, default=Path("demo_artifacts/cards"))
    p_demo.set_defaults(func=_cmd_demo)

    p_hist = sub.add_parser("history", help="List recent release-gate runs from the SQLite ledger.")
    p_hist.add_argument("--ledger-path", type=Path, default=Path("demo_artifacts/lineage.db"))
    p_hist.add_argument("--asset-name", type=str, default=None)
    p_hist.add_argument("--limit", type=int, default=20)
    p_hist.set_defaults(func=_cmd_history)

    p_insp = sub.add_parser("inspect", help="Print the full JSON audit payload for one run_id.")
    p_insp.add_argument("run_id", type=str)
    p_insp.add_argument("--ledger-path", type=Path, default=Path("demo_artifacts/lineage.db"))
    p_insp.set_defaults(func=_cmd_inspect)

    p_ver = sub.add_parser("verify-ledger", help="Verify cryptographic hash-chain integrity of the ledger.")
    p_ver.add_argument("--ledger-path", type=Path, default=Path("demo_artifacts/lineage.db"))
    p_ver.set_defaults(func=_cmd_verify_ledger)

    args = parser.parse_args(argv)
    sys.exit(args.func(args))


if __name__ == "__main__":
    main()
