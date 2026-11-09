"""Run five dev cases end to end, the way the grading machine will.
五个端到端用例测试
    python check.py

It checks that `setup()` and `decide()` run, that every trace has the five keys
with the right types, that no case takes more than 30 seconds, and that the
code does not try to reach the internet. It writes `check-traces.jsonl` and
prints the official `score.py` rows for the five cases.

This is a smoke test, not a mark. The hidden set has 50 cases, a different
policy edition and different wording.
"""
import json
import os
import socket
import sys
import threading
import urllib.parse

import harness
import rag

HERE = os.path.dirname(os.path.abspath(__file__))
CASE_IDS = ["d001", "d005", "d002", "d003", "d016"]
CALC_KEYS = [
    "loan_amount",
    "interest_rate",
    "recognised_income",
    "monthly_payment",
    "dsr",
    "stress_dsr",
    "ltv",
]
SETUP_LIMIT = 600
DECIDE_LIMIT = 30


def install_network_guard():
    """Allow only the two model endpoints; refuse every other connection."""
    allowed = set()
    for variable, default in (
        ("LLM_BASE_URL", "http://localhost:11434/v1"),
        ("EMBED_BASE_URL", "http://localhost:11434/v1"),
    ):
        parsed = urllib.parse.urlparse(os.environ.get(variable, "").strip() or default)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        hosts = {parsed.hostname}
        if parsed.hostname in ("localhost", "127.0.0.1", "::1"):
            hosts |= {"localhost", "127.0.0.1", "::1"}
        for host in hosts:
            allowed.add((host, port))
            try:
                allowed.update(result[4][:2] for result in socket.getaddrinfo(host, port))
            except socket.gaierror:
                pass

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guard(self, address, real):
        try:
            key = (address[0], address[1])
        except (TypeError, IndexError):
            key = None
        if key in allowed:
            return real(self, address)
        raise ConnectionRefusedError(
            f"check.py blocked a connection to {key}: student code gets no internet"
        )

    socket.socket.connect = lambda self, address: guard(self, address, real_connect)
    socket.socket.connect_ex = lambda self, address: guard(self, address, real_connect_ex)


def run_limited(function, seconds):
    """Run `function` with a wall-clock budget. Returns (value, error, timed_out)."""
    box = {}

    def work():
        try:
            box["value"] = function()
        except BaseException as error:  # noqa: BLE001
            box["error"] = error

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        return None, None, True
    return box.get("value"), box.get("error"), False


def shape_problems(trace):
    problems = []
    fields = trace["fields"]
    missing = [key for key in rag.FIELDS if key not in fields]
    if missing:
        problems.append("fields missing " + ", ".join(missing))
    for key in CALC_KEYS:
        value = trace["calc"].get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            problems.append(f"calc.{key} is not a number")
    if trace["decision"] not in ("approve", "reject"):
        problems.append('decision is not "approve" or "reject"')
    if not isinstance(trace["failed_rules"], list):
        problems.append("failed_rules is not a list")
    return problems


def main():
    cases = {case["id"]: case for case in harness.load_cases(os.path.join(HERE, "cases-dev.jsonl"))}
    chosen = [cases[case_id] for case_id in CASE_IDS]

    install_network_guard()
    try:
        import system
    except Exception as error:  # noqa: BLE001
        sys.exit(f"FAIL: system.py cannot be imported: {type(error).__name__}: {error}")

    print("setup ...")
    _, error, timed_out = run_limited(lambda: system.setup(os.path.join(HERE, "policy-2026")), SETUP_LIMIT)
    if timed_out:
        sys.exit(f"FAIL: setup() did not finish in {SETUP_LIMIT}s")
    if error is not None:
        sys.exit(f"FAIL: setup() raised {type(error).__name__}: {error}")
    print("setup ok\n")

    rows = []
    failed = False
    for case in chosen:
        trace, error, timed_out = run_limited(lambda: system.decide(case["text"]), DECIDE_LIMIT)
        if timed_out:
            print(f"FAIL {case['id']}: decide() did not finish in {DECIDE_LIMIT}s")
            failed = True
            continue
        if error is not None:
            print(f"FAIL {case['id']}: decide() raised {type(error).__name__}: {error}")
            failed = True
            continue
        normalized = harness.normalize_trace(trace)
        problems = shape_problems(normalized)
        status = "ok" if not problems else "shape"
        print(
            f"{case['id']:<5} level {case.get('level')}  "
            f"decision {normalized['decision'] or '(none)':<8} "
            f"fields {len(normalized['fields'])}/13  calc {len(normalized['calc'])}/7"
            + ("" if not problems else "\n      " + "; ".join(problems))
        )
        if problems:
            failed = True
        rows.append(
            {
                "id": case["id"],
                "level": case.get("level"),
                "status": status,
                **normalized,
            }
        )

    out = os.path.join(HERE, "check-traces.jsonl")
    harness.write_traces(rows, out)
    print(f"\nwrote {out}\n")

    score_output = harness.call_score(
        os.path.join(HERE, "cases-dev.jsonl"),
        out,
        os.path.join(HERE, "score.py"),
    )
    print(score_output)

    if failed:
        print("\ncheck.py: at least one case did not produce a usable trace.")
        return 1
    print("\ncheck.py: all five cases produced a usable trace.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
