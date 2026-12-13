"""One-command pipeline: generate root output.csv for every scored request.

    python main.py

Runs the full agent (evidence -> structured reasoning -> deterministic
allocation -> output cells -> validation) over all scored requests and writes:
- ../output.csv            official submission output (generated, never hand-edited)
- ../output/reasoning/*.json  per-case structured reasoning packages (audit)
- ../output/validation.txt    validation summary

Exit code 0 only when generation AND validation both pass. Options:
    python main.py --limit N     plan only the first N requests (smoke runs)
    python main.py --no-validate skip the validation pass (not for submission)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from config import DEFAULT_CONFIG
from data_loader import DatasetStore
from planner import plan_all
from reasoning import UsageLog
from validate import validate_output
from writer import write_output_csv, write_reasoning_files


def main(argv: list[str]) -> int:
    limit = None
    run_validate = True
    args = argv[1:]
    if "--limit" in args:
        limit = int(args[args.index("--limit") + 1])
    if "--no-validate" in args:
        run_validate = False

    started = time.time()
    store = DatasetStore()
    requests = store.scored_requests
    if limit is not None:
        requests = requests[:limit]

    usage = UsageLog()
    plans = plan_all(store, requests, usage=usage)
    root = DEFAULT_CONFIG.repo_root
    output_csv = root / "output.csv"
    write_output_csv(output_csv, plans)
    write_reasoning_files(root / "output" / "reasoning", plans)
    print(f"planned {len(plans)} requests in {time.time() - started:.1f}s -> {output_csv}")
    print(f"reasoning engine: model_calls={usage.model_calls} fallback_used={usage.fallback_used}")

    if not run_validate:
        return 0
    rep = validate_output(output_csv, store)
    summary = f"validation: {rep.checks_run} checks, {len(rep.errors)} errors -> {'PASS' if rep.ok else 'FAIL'}"
    print(summary)
    with open(root / "output" / "validation.txt", "w", encoding="utf-8") as fh:
        fh.write(summary + "\n")
        for err in rep.errors:
            fh.write("FAIL: " + err + "\n")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
