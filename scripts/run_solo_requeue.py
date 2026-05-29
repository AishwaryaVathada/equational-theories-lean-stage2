#!/usr/bin/env python3
"""Two-pass Solo runner with timeout-based requeue and CSV tracking.

Behavior:
  - Pass 1 runs each problem with a short timeout (default: 120s).
  - If a problem times out in Pass 1, it is queued to the end exactly once.
  - Pass 2 reruns only the queued problems with the normal Solo timeout
    from the config and never requeues again.
  - After each problem, progress is printed and CSV/JSON artifacts are updated.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.proxy import load_config, load_problems, run_solver


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
        raise


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sequence",
        "pass_name",
        "id",
        "eq1_id",
        "eq2_id",
        "elapsed_seconds",
        "solved",
        "verdict",
        "llm_calls",
        "judge_calls",
        "timed_out",
        "requeued",
        "issue",
    ]
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        newline="",
        delete=False,
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    ) as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
        tmp_name = fh.name
    os.replace(tmp_name, path)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _truthy(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _extract_issue(result: dict[str, Any]) -> str:
    log = result.get("log") or []
    for entry in reversed(log):
        kind = entry.get("type")
        if kind == "timeout":
            return str(entry.get("message") or "solver timeout")
        if kind == "error":
            return str(entry.get("message") or "runner error")
        if kind == "judge":
            resp = entry.get("response") or {}
            status = resp.get("status", "unknown")
            detail = (
                resp.get("message")
                or resp.get("stderr")
                or resp.get("error")
                or ""
            )
            return f"judge {status}: {detail}".strip(": ").strip()
        if kind == "llm":
            resp = entry.get("response") or {}
            if resp.get("error"):
                return f"llm error: {resp['error']}"
        if kind == "solver_stderr":
            tail = (entry.get("tail") or "").strip()
            if tail:
                one_line = " ".join(tail.splitlines())
                return f"solver stderr: {one_line[:240]}"
    return "unsolved without explicit error"


def _timed_out(result: dict[str, Any]) -> bool:
    return any((entry.get("type") == "timeout") for entry in (result.get("log") or []))


def _bar(done: int, total: int, width: int = 24) -> str:
    filled = 0 if total == 0 else int(width * done / total)
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def _print_progress(
    *,
    done: int,
    total: int,
    solved: int,
    queued_remaining: int,
    problem_id: str,
    pass_name: str,
    solved_problem: bool,
    issue: str,
    elapsed: float,
) -> None:
    state = "SOLVED" if solved_problem else "UNSOLVED"
    print(
        f"{_bar(done, total)} {done}/{total}  solved={solved}  "
        f"queued_left={queued_remaining}  pass={pass_name}  "
        f"{problem_id}  {state}  t={elapsed:.1f}s"
    )
    if not solved_problem:
        print(f"  issue: {issue}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--submission", required=True, help="Path to submission directory")
    ap.add_argument("--problems", required=True, help="Path to problems JSON/JSONL")
    ap.add_argument("--config", default=None, help="Config path (default: pipeline/config.json)")
    ap.add_argument("--first-pass-timeout", type=int, default=120,
                    help="Timeout in seconds for pass 1 before requeueing")
    ap.add_argument("--problem-ids", default=None, help="Comma-separated subset of IDs")
    ap.add_argument("--json-output", default=None, help="Path to results JSON")
    ap.add_argument("--csv-output", default=None, help="Path to results CSV")
    ap.add_argument("--resume-pass2", action="store_true",
                    help="Resume only queued pass-2 problems from existing CSV/JSON outputs")
    args = ap.parse_args()

    config = load_config(args.config)
    problems = load_problems(args.problems)
    if args.problem_ids:
        wanted = {item.strip() for item in args.problem_ids.split(",") if item.strip()}
        problems = [prob for prob in problems if prob["id"] in wanted]
    if not problems:
        print("error: no problems selected", file=sys.stderr)
        return 2

    submission_name = Path(args.submission).name
    problem_set_name = Path(args.problems).stem
    default_base = ROOT / "pipeline" / "results" / f"{submission_name}__{problem_set_name}__requeue"
    json_output = Path(args.json_output) if args.json_output else default_base.with_suffix(".json")
    csv_output = Path(args.csv_output) if args.csv_output else default_base.with_suffix(".csv")

    pass1_config = copy.deepcopy(config)
    pass1_config["solver"]["timeout_seconds"] = int(args.first_pass_timeout)
    full_timeout = int(config["solver"]["timeout_seconds"])

    print(f"Submission:         {args.submission}")
    print(f"Problems:           {len(problems)}")
    print(f"Pass 1 timeout:     {args.first_pass_timeout}s")
    print(f"Pass 2 timeout:     {full_timeout}s")
    print(f"JSON output:        {json_output}")
    print(f"CSV output:         {csv_output}")
    print()

    rows: list[dict[str, Any]] = _read_csv_rows(csv_output) if args.resume_pass2 else []
    json_rows: list[dict[str, Any]] = (
        json.loads(json_output.read_text(encoding="utf-8"))
        if args.resume_pass2 and json_output.exists()
        else []
    )
    queued: list[dict[str, Any]] = []
    solved_count = sum(1 for row in rows if _truthy(row.get("solved")))
    completed_problems = sum(1 for row in rows if not _truthy(row.get("requeued")))
    sequence = max((int(row.get("sequence", 0)) for row in rows), default=0)
    total = len(problems)

    def _persist() -> None:
        _atomic_write_text(json_output, json.dumps(json_rows, indent=2, ensure_ascii=False))
        _write_csv(csv_output, rows)

    def _run_one(problem: dict, run_config: dict[str, Any], pass_name: str, may_requeue: bool) -> None:
        nonlocal sequence, solved_count, completed_problems
        sequence += 1
        t0 = time.time()
        result = run_solver(args.submission, problem, run_config)
        elapsed = time.time() - t0
        timed_out = _timed_out(result)
        solved_problem = bool(result.get("solved"))
        requeued = bool(may_requeue and timed_out and not solved_problem)
        issue = "" if solved_problem else _extract_issue(result)
        if solved_problem:
            solved_count += 1
        if not requeued:
            completed_problems += 1
        row = {
            "sequence": sequence,
            "pass_name": pass_name,
            "id": problem["id"],
            "eq1_id": problem["eq1_id"],
            "eq2_id": problem["eq2_id"],
            "elapsed_seconds": round(elapsed, 2),
            "solved": solved_problem,
            "verdict": result.get("verdict"),
            "llm_calls": result.get("llm_calls", 0),
            "judge_calls": result.get("judge_calls", 0),
            "timed_out": timed_out,
            "requeued": requeued,
            "issue": ("requeued after 120s timeout" if requeued else issue),
        }
        rows.append(row)
        json_rows.append({
            "id": problem["id"],
            "eq1_id": problem["eq1_id"],
            "eq2_id": problem["eq2_id"],
            "pass_name": pass_name,
            "elapsed_seconds": round(elapsed, 2),
            **result,
        })
        if requeued:
            queued.append(problem)
        _persist()
        done = len(rows)
        _print_progress(
            done=completed_problems,
            total=total,
            solved=solved_count,
            queued_remaining=sum(1 for row in rows if row["requeued"]) - sum(
                1 for row in rows if row["pass_name"] == "pass2"
            ),
            problem_id=problem["id"],
            pass_name=pass_name,
            solved_problem=solved_problem,
            issue=row["issue"],
            elapsed=elapsed,
        )

    if args.resume_pass2:
        already_done_pass2 = {
            row["id"] for row in rows if row.get("pass_name") == "pass2"
        }
        queued_ids = [
            row["id"]
            for row in rows
            if _truthy(row.get("requeued")) and row["id"] not in already_done_pass2
        ]
        queued = [problem for problem in problems if problem["id"] in queued_ids]
        print(f"Resuming pass 2 for {len(queued)} queued problem(s).")
        print()
        for problem in queued:
            _run_one(problem, config, "pass2", may_requeue=False)
    else:
        for problem in problems:
            _run_one(problem, pass1_config, "pass1", may_requeue=True)

        queued_total = len(queued)
        if queued_total:
            print()
            print(f"Starting pass 2 for {queued_total} queued problem(s) with full timeout {full_timeout}s.")
            print()
        for problem in queued:
            _run_one(problem, config, "pass2", may_requeue=False)

    total_attempts = len(rows)
    unresolved = sum(1 for row in rows if not row["solved"] and not row["requeued"])
    print()
    print(
        f"Final: solved={solved_count}  original_problems={total}  "
        f"attempts={total_attempts}  unresolved_attempts={unresolved}"
    )
    print(f"Results JSON: {json_output}")
    print(f"Results CSV:  {csv_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
