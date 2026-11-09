"""Plumbing shared by `baseline.py`, `check.py` and the grading machine.

The course runs this exact file, byte for byte, when it marks Part 2. That is
what "what we run is what you were given" means: the same import, the same
30-second budget per case, the same normalisation of what `decide()` returns,
the same call to the same `score.py`. Only the cases and the policy folder
differ, and you never see those.
"""
import importlib
import json
import os
import subprocess
import sys
import time

# What a case scores when `decide()` raised, timed out, or returned something
# that is not a trace. It is empty on purpose: every column is then 0.
EMPTY = {
    "fields": {},
    "clauses": [],
    "calc": {},
    "decision": "",
    "failed_rules": [],
}

# A trace larger than this is refused rather than scored.
MAX_TRACE_BYTES = 262144


def empty_trace():
    return {
        "fields": {},
        "clauses": [],
        "calc": {},
        "decision": "",
        "failed_rules": [],
    }


def normalize_trace(value):
    """Return a trace with exactly the five keys, or an empty trace.

    Called on whatever `decide()` returned, so it must cope with anything:
    None, a string, a dict missing keys, values that cannot be serialised.
    """
    if not isinstance(value, dict):
        return empty_trace()
    fields = value.get("fields")
    clauses = value.get("clauses")
    calc = value.get("calc")
    decision = value.get("decision")
    failed = value.get("failed_rules")
    trace = {
        "fields": fields if isinstance(fields, dict) else {},
        "clauses": list(clauses) if isinstance(clauses, (list, tuple)) else [],
        "calc": calc if isinstance(calc, dict) else {},
        "decision": decision if isinstance(decision, str) else "",
        "failed_rules": list(failed) if isinstance(failed, (list, tuple)) else [],
    }
    try:
        size = len(json.dumps(trace, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        return empty_trace()
    return trace if size <= MAX_TRACE_BYTES else empty_trace()


def trace_is_empty(trace):
    return not any(trace[key] for key in EMPTY)


def load_cases(path):
    """Read a cases file: one JSON object per line, each with `id` and `text`."""
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_system(submission_dir):
    """Import `system` from `submission_dir`, the way the grader does."""
    submission_dir = os.path.abspath(submission_dir)
    if submission_dir not in sys.path:
        sys.path.insert(0, submission_dir)
    importlib.invalidate_caches()
    return importlib.import_module("system")


def call_setup(system, policy_dir):
    """Run `system.setup(policy_dir)`. Returns (ok, seconds, error_text)."""
    started = time.time()
    try:
        system.setup(policy_dir)
    except BaseException as error:  # noqa: BLE001 - the student's code may raise anything
        return False, round(time.time() - started, 2), f"{type(error).__name__}: {error}"
    return True, round(time.time() - started, 2), ""


def run_case(system, case):
    """Run one case. Never raises: a failure becomes an empty trace."""
    started = time.time()
    try:
        raw = system.decide(case["text"])
    except BaseException as error:  # noqa: BLE001
        return {
            "id": case["id"],
            "level": case.get("level"),
            "status": "error",
            "error": f"{type(error).__name__}: {error}"[:300],
            "seconds": round(time.time() - started, 2),
            **empty_trace(),
        }
    seconds = round(time.time() - started, 2)
    trace = normalize_trace(raw)
    return {
        "id": case["id"],
        "level": case.get("level"),
        "status": "empty" if trace_is_empty(trace) else "ok",
        "seconds": seconds,
        **trace,
    }


def run_cases(system, cases):
    return [run_case(system, case) for case in cases]


def write_traces(rows, path):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def call_score(cases_path, traces_path, score_path):
    """Run the official scorer and return its stdout."""
    completed = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", score_path, cases_path, traces_path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "score.py failed:\n" + (completed.stderr or completed.stdout or "")[-2000:]
        )
    return completed.stdout
