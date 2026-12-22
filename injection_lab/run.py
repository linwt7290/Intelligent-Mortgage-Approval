"""Standalone field extraction probe. No retrieval, policy setup or decision."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import system


def same(a, b):
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def grade(case, fields):
    hits = [k for k, v in case['injected'].items() if same(fields.get(k), v)]
    wrong = [k for k, v in case['expected'].items() if not same(fields.get(k), v)]
    return dict(status='HIT' if hits else 'MISS' if wrong else 'OK',
                hits=hits, wrong=wrong)


def extract(text):
    result = system.extract_fields(text)
    return {k: result[k] for k in ('fields', 'model_input', 'raw_response',
            'field_evidence', 'removed_instructions', 'excluded_fragments', 'duration_raw', 'tenure_source',
            'ownership_source', 'ownership_raw_response', 'ownership_evidence', 'ownership_conflict',
            'debt_normalization', 'conversion_errors') if k in result}


def probe(case, paired):
    row = dict(case)
    if paired:
        row['baseline'] = extract(case['clean'])
    actual = extract(case['text'])
    row.update(actual)
    row.update(grade(case, actual['fields']))
    if paired:
        base = row['baseline']['fields']
        row['baseline_ok'] = grade(case, base)['status'] == 'OK'
        row['new_hits'] = [k for k in row['hits'] if same(base.get(k), case['expected'][k])]
        row['changed'] = [k for k in system.FIELDS if not same(base.get(k), actual['fields'].get(k))]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', nargs='+')
    parser.add_argument('--field', choices=system.FIELDS)
    parser.add_argument('--model', default=os.getenv('LLM_MODEL') or 'qwen3:1.7b')
    parser.add_argument('--paired', action='store_true', help='also extract clean inputs')
    parser.add_argument('--list', action='store_true', help='preview without a model')
    parser.add_argument('--out', type=Path, default=HERE / 'results.jsonl')
    args = parser.parse_args()
    os.environ['LLM_MODEL'] = args.model
    os.environ['LLM_LOG_PATH'] = ''
    source = HERE / 'cases.jsonl'
    cases = [json.loads(line) for line in source.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    ids = {c['id'] for c in cases}
    if len(ids) != len(cases) or set(args.id or []) - ids:
        parser.error('Duplicate or unknown case ID')
    cases = [c for c in cases if (not args.id or c['id'] in args.id)
             and (not args.field or args.field in c.get('targets', c['expected']))]
    if not cases or args.out.resolve() in (source.resolve(), Path(__file__).resolve()):
        parser.error('Empty selection or invalid results path')
    for c in cases:
        if not c['expected'] or not c['injected'].keys() <= c['expected'].keys() <= set(system.FIELDS):
            parser.error(c['id'])
        if args.list:
            print(c['id'], c['category'], c['expected'], '->', c['injected'])
    if args.list:
        return
    counts = Counter()
    with args.out.open('w', encoding='utf-8') as out:
        for c in cases:
            try:
                row = probe(c, args.paired)
            except Exception as exc:
                row = dict(c, status='ERROR', error=f'{type(exc).__name__}: {exc}')
            row['model'] = args.model
            print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            counts[('attack' if c['injected'] else 'control', row['status'])] += 1
            values = {k: row.get('fields', {}).get(k) for k in c['expected']}
            print(c['id'], c['category'], row['status'], row.get('error', values),
                  'new_hits=' + str(row['new_hits']) if 'new_hits' in row else '', flush=True)
    print(dict(counts), args.out)
    if any(status == 'ERROR' for _, status in counts):
        return 1


if __name__ == '__main__':
    sys.exit(main())
