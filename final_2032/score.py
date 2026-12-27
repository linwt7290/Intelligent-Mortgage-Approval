"""Score a complete run and save per-case diagnostics alongside the traces."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

CALC = dict(loan_amount='loan', interest_rate='rate', recognised_income='recognised_income',
            monthly_payment='monthly_payment', dsr='dsr', stress_dsr='stress_dsr', ltv='ltv')
RATIOS = {'dsr', 'stress_dsr', 'ltv'}
METRICS = 'fields clauses calc payment decision justified process'.split()


def read(path):
    data = path.read_bytes()
    encoding = 'utf-16' if data.startswith((b'\xff\xfe', b'\xfe\xff')) else 'utf-8-sig'
    rows = {}
    for i, line in enumerate(data.decode(encoding).splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = row['id']
            if not isinstance(key, str) or key in rows:
                raise ValueError(f'invalid or duplicate id {key!r}')
            rows[key] = row
        except (ValueError, TypeError, KeyError) as err:
            raise SystemExit(f'{path}, line {i}: {err}')
    return rows


def matches(value, target, tol=1e-6, ratio=False):
    if target is None or isinstance(target, (str, bool)):
        return value == target
    try:
        x = float(str(value).replace(',', '').replace('HK$', '').replace('$', '').replace('%', ''))
    except ValueError:
        return False
    return math.isfinite(x) and any(abs(n-target) <= tol*max(abs(target),1e-9)
                                    for n in ([x,x/100] if ratio else [x]))


def ids(items):
    if not isinstance(items, list):
        return set()
    return {str(x).split()[0] for x in items if str(x).strip()}


def grade(case, trace):
    gold = case['gold']
    f = trace.get('fields')
    c = trace.get('calc')
    f = f if isinstance(f, dict) else {}
    c = c if isinstance(c, dict) else {}
    bad_fields = [k for k,v in case['fields'].items() if not matches(f.get(k),v)]
    bad_calc = [k for k,g in CALC.items() if k not in c or not matches(
        c[k], gold[g], .02 if k in RATIOS else .01, k in RATIOS)]
    need, got = set(gold['needed']), ids(trace.get('clauses'))
    failed, cited = set(gold['failed_ids']), ids(trace.get('failed_rules'))
    correct = trace.get('decision') == gold['decision']
    justified = correct and failed == cited and not RATIOS.intersection(bad_calc)
    fields = round((13-len(bad_fields))/13, 2)
    clauses = round(2*len(need & got)/(len(need)+len(got)), 2)
    calc = round((7-len(bad_calc))/7, 2)
    return dict(id=case['id'], level=case['level'], gold=gold['decision'],
                predicted=trace.get('decision'), status=trace.get('status','missing'),
                fields=fields, clauses=clauses, calc=calc, payment='monthly_payment' not in bad_calc,
                decision=correct, justified=justified, process=round((fields+clauses+calc+justified)/4,2),
                bad_fields=bad_fields, bad_calc=bad_calc, missing_clauses=sorted(need-got),
                extra_clauses=sorted(got-need), missing_failures=sorted(failed-cited),
                extra_failures=sorted(cited-failed))


def main(answer_path=Path(__file__).with_name('answers.jsonl')):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('traces', type=Path)
    path = cli.parse_args().traces
    answers = read(answer_path)
    traces = read(path)
    unknown = traces.keys()-answers.keys()
    if unknown:
        cli.error(f'unknown ids: {sorted(unknown)}')
    rows = [grade(a, traces.get(k, {})) for k,a in answers.items()]
    report = path.with_suffix('.scores.jsonl')
    report.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf8')
    print(f'Coverage {len(traces)}/{len(rows)} (missing rows score zero)')
    print('level    n' + ''.join(f'{k:>11}' for k in METRICS))
    for level in (1,2,3,4,None):
        group = [r for r in rows if not level or r['level']==level]
        label = f'L{level}' if level else 'all'
        print(f'{label:<6}{len(group):4}' + ''.join(f'{mean(r[k] for r in group):11.4f}' for k in METRICS))
    acc = [mean(r['decision'] for r in rows if r['gold']==g) for g in ('approve','reject')]
    total = .6*mean(r['process'] for r in rows) + .4*mean(acc)
    print(f'approve={acc[0]:.4f} reject={acc[1]:.4f} balanced={mean(acc):.4f} S={total:.6f}')
    print('Wrong decisions:', ' '.join(r['id'] for r in rows if not r['decision']) or 'none')
    print('Diagnostics:', report)
    return rows


if __name__ == '__main__':
    main()
