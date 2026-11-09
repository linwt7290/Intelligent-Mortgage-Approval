# Score traces stage by stage.  Usage: python score.py cases.jsonl traces.jsonl
# Self-contained: the gold answers come from the cases file, so this script reveals no rules.
# The process counts as much as the answer: every intermediate number is checked, and a decision
# counts as "justified" only if the failed rules named are exactly the ones that failed AND the
# numbers those rules test (DSR, stressed DSR, loan-to-value) are right; an empty list is easy to guess.
import json, sys
FIELDS = ["age", "employment_type", "months_in_job", "base_salary", "guaranteed_bonus_months", "variable_income",
          "rental_income", "self_employed_profit", "existing_debt", "property_price", "down_payment", "term_years",
          "first_time_buyer"]
CALC = {"loan_amount": "loan", "interest_rate": "rate", "recognised_income": "recognised_income",
        "monthly_payment": "monthly_payment", "dsr": "dsr", "stress_dsr": "stress_dsr", "ltv": "ltv"}
C = {c["id"]: c for c in map(json.loads, open(sys.argv[1], encoding="utf-8"))}

def num(x):
    try: return float(str(x).replace(",", "").replace("%", "").replace("HK$", "").replace("$", ""))
    except (TypeError, ValueError): return None
def close(a, b, tol=0.01): return a is not None and abs(a - b) <= tol * max(abs(b), 1e-9)
def rule_ids(xs): return {str(x).split()[0] for x in (xs or [])}
def f1(got, need):   # rules found: listing too few or too many both cost
    if not got or not need: return 0.0
    hit = len(got & need)
    return 0.0 if not hit else 2 * hit / (len(got) + len(need))

rows = []
for t in map(json.loads, open(sys.argv[2], encoding="utf-8")):
    c = C[t["id"]]; g = c["gold"]; f = t.get("fields") or {}; calc = t.get("calc") or {}
    field_acc = sum(f.get(k) == v or (isinstance(v, (int, float)) and not isinstance(v, bool) and close(num(f.get(k)), v, 1e-6))
                    for k, v in c["fields"].items()) / len(FIELDS)
    steps = {}
    for k, gk in CALC.items():
        x = num(calc.get(k))
        if k in ("dsr", "stress_dsr", "ltv"):
            # Accept a ratio written as 0.456 or as 45.6. Trying both is safer than
            # the old "divide by 100 when above 2" rule, which misread a true DSR
            # above 200% (a rejected applicant with a very large loan).
            steps[k] = (x is None) if g[gk] is None else (
                x is not None and (close(x, g[gk], 0.02) or close(x / 100, g[gk], 0.02)))
        else:
            steps[k] = (x is None) if g[gk] is None else close(x, g[gk], 0.01)
    right = t.get("decision") == g["decision"]
    justified = (right and rule_ids(t.get("failed_rules")) == set(g["failed_ids"])
                 and steps["dsr"] and steps["stress_dsr"] and steps["ltv"])
    r = {"id": t["id"], "level": c.get("level"), "gold": g["decision"],
         "fields": round(field_acc, 2), "clauses": round(f1(rule_ids(t.get("clauses")), set(g["needed"])), 2),
         "calc": round(sum(steps.values()) / len(steps), 2), "payment": steps["monthly_payment"],
         "decision": right, "justified": justified, "seconds": t.get("seconds")}
    r["process"] = round((r["fields"] + r["clauses"] + r["calc"] + justified) / 4, 2)
    rows.append(r); print(r)

def mean(rs, k): return round(sum(r[k] for r in rs) / len(rs), 2) if rs else None
print("\nby level   " + " ".join(f"{k:>9}" for k in ("fields", "clauses", "calc", "payment", "decision", "justified", "process")))
for name, rs in [(f"L{l}", [r for r in rows if r["level"] == l]) for l in (1, 2, 3, 4)] + [("all", rows)]:
    if rs: print(f"{name:<6}n={len(rs):<3}" + " ".join(f"{mean(rs, k):>9}" for k in ("fields", "clauses", "calc", "payment", "decision", "justified", "process")))
app = [r for r in rows if r["gold"] == "approve"]; rej = [r for r in rows if r["gold"] == "reject"]
a, b = mean(app, "decision"), mean(rej, "decision")
print(f"\ndecision on gold-approve cases {a} (n={len(app)}), on gold-reject cases {b} (n={len(rej)}), "
      f"balanced {round((a + b) / 2, 2) if None not in (a, b) else None}  (always-approve scores 0.5)")
