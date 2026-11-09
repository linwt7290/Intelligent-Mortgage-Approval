"""Run your system over a case file and print one trace per line.
所有用例测试
    python baseline.py cases-dev.jsonl policy-2026
    python baseline.py cases-dev.jsonl policy-2026 d001 d030      # a few cases

This is the same runner the course uses, so what you see here is what the
grader will see (apart from the cases and the policy edition). Pipe the output
to a file, then score it:

    python baseline.py cases-dev.jsonl policy-2026 > my-traces.jsonl
    python score.py cases-dev.jsonl my-traces.jsonl

The 200 dev cases are the development set. The course marks on a different,
unseen set; tune the method, not the case ids.
"""
import json
import sys

import harness
import rag  # noqa: F401 - the baseline is built on your rag.py
import system


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    cases = harness.load_cases(sys.argv[1])
    wanted = set(sys.argv[3:])
    if wanted:
        cases = [case for case in cases if case["id"] in wanted]
        missing = wanted - {case["id"] for case in cases}
        if missing:
            sys.exit("no such case: " + ", ".join(sorted(missing)))

    system.setup(sys.argv[2])
    # rows = harness.run_cases(system, cases)
    # for row in rows:
        #print(json.dumps(row, ensure_ascii=False), flush=True)
    rows = []
    total = len(cases)
    for completed, case in enumerate(cases, start=1):
        row = harness.run_case(system, case)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        print(
            f"\rCompleted {completed}/{total} cases",
            end="",
            file=sys.stderr,
            flush=True,
        )


    seconds = [row["seconds"] for row in rows]
    empty = sum(1 for row in rows if row["status"] != "ok")
    print(
        f"\n{len(rows)} cases, {empty} empty, "
        f"mean {sum(seconds) / len(seconds):.1f}s, max {max(seconds):.1f}s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
