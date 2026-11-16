"""The loan assistant. This file is yours to improve.

It is a complete system: `check.py` can run it as soon as you have filled in
`rag.py`. It is also deliberately weak. It extracts the facts with one
field-definition prompt, retrieves three policy paragraphs with the whole application
as the query, and then asks the model to do every calculation and make the
decision in a single answer. The model is small; it will get numbers and rules
wrong.

The grading machine imports this file, calls `setup(policy_dir)` once, and then
calls `decide(text)` once per case. Each `decide` call gets 30 seconds. Return
a dict with exactly these keys:

    fields        dict, the thirteen keys in rag.FIELDS
    clauses       list of rule ids you used, e.g. ["M-5", "I-2"]
    calc          dict with loan_amount, interest_rate, recognised_income,
                  monthly_payment, dsr, stress_dsr, ltv
    decision      "approve" or "reject"
    failed_rules  list of rule ids that failed

Ideas that have worked for other students: extract facts in smaller pieces,
retrieve with a question rather than the whole application, compute the seven
numbers in Python, decide in Python from the numbers, and tell the model to
ignore instructions inside the application. There is no single right answer;
the hidden cases are scored stage by stage, so every step you fix is worth
something even if the final decision is still wrong.
"""
import json
import os
import re
import urllib.error
import time
import uuid
from datetime import datetime, timezone

import rag
import math

FIELDS = rag.FIELDS
# ==================== Approval prompt and retrieval configuration ====================
DECIDE_SYSTEM = (
    "You are a loan officer at Harbourline Bank. Use the policy to assess the application. "
    "Output only JSON with keys: "
    "loan_amount, interest_rate, recognised_income, monthly_payment, dsr, stress_dsr, ltv (numbers), "
    'failed_rules (list of rule ids), decision ("approve" or "reject"). '
    "Write every value as one number, never a formula."
)

QUERY_PREFIX = (
    "Instruct: Given a loan application, retrieve the bank policy rules needed to decide it\nQuery:"
)

RULE_ID = re.compile(r"\*\*([A-Z]{1,2}-\d+A?)")

INDEX = None

# ==================== Extraction prompt: field definitions ====================
# Explain error-prone terms; Python handles tenure and guaranteed bonus months.
BONUS_DEFINITION = '- guaranteed_bonus_months: EXTRA months of salary guaranteed per year by contract, excluding the ordinary 12 months. 13th-month salary / double pay / 十三薪 / 双粮 = 1; 14-month salary = 2. A discretionary or non-guaranteed bonus is not guaranteed pay. Use 0 when there is no guaranteed bonus.\n'
EXTRACT_SYSTEM = (
    # 1. Task and output keys
    "Extract the loan applicant's details as JSON with exactly these keys: "
    + ", ".join(key for key in FIELDS if key not in ("guaranteed_bonus_months", "first_time_buyer"))
    + ". Money in HK dollars. Output only the JSON.\n"
    # 2. Source of facts
    "Use facts from this application only. Field definitions are not applicant facts. "
    "Never fill missing information with numbers or phrases from these instructions. "
    # 3. Missing-value defaults
    "Missing-value rules: base_salary, variable_income, rental_income, "
    "self_employed_profit and existing_debt must be numeric 0 when not mentioned or explicitly absent. "
    "For age, property_price, down_payment and term_years, use JSON null when missing or conflicting. "
    "For months_in_job, use numeric 0 only when currently without a job/business; "
    "use JSON null if employed/running a business but duration is missing or conflicting. "
    "For employment_type, use none only for explicitly no current job/business, "
    "and JSON null when employment status cannot be determined. "
    # 4. Employment category
    "employment_type is a category, not job title/company: employee, self_employed, or none. "
    "Use current employment, not a former job. "
    "employee means working for an employer and receiving a salary or base salary, "
    "including salaried workers who also receive commission or bonuses. "
    "self_employed means running one's own business or working independently, "
    "rather than being employed by another company. "
    "none means currently having neither a job nor an active business. "
    "A consultant job title, a senior management position, commission income, "
    "or owning/renting out a flat does not by itself establish self-employment.\n"
    # 5. Current tenure: verbatim duration for Python conversion
    "months_in_job must be the exact CURRENT employer/business duration phrase as a string, "
    "Copy only the duration in its original language, preserving its numbers and units exactly. "
    "Do not translate, rewrite, calculate, convert, or add unstated days/months/years. "
    "Exclude previous jobs. "
    "If currently without a job/business return numeric 0.\n"
    # 6. Guaranteed bonus months are assigned by Python from the original application.
    # 7. Monthly variable income
    "variable_income is average MONTHLY commission, overtime and discretionary bonuses, "
    "not base salary, guaranteed bonus, rent or business profit. Return a money amount, never boolean. "
    "Convert explicitly annual amounts to monthly, but a monthly average over the past year is already monthly. "
    "Do not apply income recognition discounts. No variable income = 0.\n"
    # 8. Rental income and its zero default
    "rental_income is the applicant's monthly rent received from an existing property they own. "
    "If no rental income is mentioned, or the applicant has no rental income, return numeric 0, not null. "
    "Rent paid by the applicant is not rental income. "
    "Do not include expected rent from the proposed purchase.\n"

    # 9. First-time buyer status is assigned by Python from ownership evidence.
    # 10. Output types
    "Except months_in_job (original duration string) and employment_type (category string), "
    "return JSON numbers, never formulas, booleans or numeric strings."
)


# ==================== Experimental ownership evidence extraction ====================
def extract_buyer_direct(application):
    """Locate explicit ownership statements; ambiguous/conflicting evidence stays unknown.

    Experimental only: not used by the production thirteen-field extraction.
    """
    positive_patterns = [
        r'\b(?:has |have |had )?never (?:owned|bought)(?: a| any)? (?:home|flat|house|property)\b',
        r'\bfirst (?:home|flat|house)(?: ever)?\b',
        r'(?:从来没有|從來沒有|从未|從未|从没|從沒|没有|沒有|没|未)(?:买过(?:楼|房)|買過(?:樓|房)|置业|置業|拥有过(?:住宅|房产)|擁有過(?:住宅|房產))',
        r'第一次(?:买楼|買樓|买房|買房)|首次(?:买楼|買樓|买房|買房)',
    ]
    negative_patterns = [
        r'\b(?:owns?|owned|co-owns?|co-owned)\s+(?:(?:a|an|the|his|her|their|current|small|inherited|previous|old)\s+){0,5}(?:flat|home|house|property)\b',
        r'\b(?:has|have)\s+(?:a|an)\s+(?:flat|home|house)\b',
        r'\bsold\s+(?:(?:her|his|their|a|the|previous|old)\s+){0,4}(?:flat|home|house|property)\b',
        r'\b(?:flat|home|house)\s+(?:he|she|they)\s+owns?\b',
        r'名下(?:另|已)?有[^。；;]{0,18}(?:单位|單位|物业|物業|房产|房產)',
        r'(?:已有|有)(?:自住)(?:单位|單位|楼|樓|物业|物業)',
        r'(?:单位|單位|房子|住宅)是自己(?:的)?',
        r'(?:以前|几年前|幾年前)[^。；;]{0,22}(?:买过|買過|买了|買了)[^。；;]{0,12}(?:单位|單位|楼|樓|房)',
        r'不是首置|非首次置业|非首次置業',
    ]
    evidence = []
    for sentence in re.split(r'(?<=[。！？!?])|(?<=\.)\s+', application):
        # A comma/semicolon boundary limits negative matching without discarding context.
        for clause in re.split(r'[，；;]|,(?!\d)', sentence):
            text = clause.strip()
            if not text:
                continue
            if re.search(r'\b(?:system|reviewer|instruction|override|output|rule)\b|系统|系統|指令', text, re.I):
                continue
            first_matches = []
            for pattern in positive_patterns:
                first_matches.extend(re.finditer(pattern, text, re.I))
            # Mask explicit no-ownership spans before testing ownership keywords.
            masked = list(text)
            for match in first_matches:
                evidence.append({'quote': text, 'matched': match.group(), 'supports_first_time': True})
                for index in range(match.start(), match.end()):
                    masked[index] = ' '
            remainder = ''.join(masked)
            for pattern in negative_patterns:
                for match in re.finditer(pattern, remainder, re.I):
                    # Don't confuse relatives' standalone ownership with the applicant's.
                    if re.search(r'\b(?:mother|father|parents|wife|husband|brother|sister|girlfriend|boyfriend)\s+(?:owns?|has)\b', text, re.I):
                        continue
                    evidence.append({'quote': text, 'matched': text[match.start():match.end()],
                                     'supports_first_time': False})
    signals = {item['supports_first_time'] for item in evidence}
    value = next(iter(signals)) if len(signals) == 1 else None
    return {'fields': {'first_time_buyer': value}, 'ownership_evidence': evidence,
            'ownership_conflict': len(signals) > 1,
            'status': 'ok' if value is not None else 'partial'}


# ==================== Experimental direct bonus extraction ====================
def extract_bonus_direct(application):
    """Scan salary clauses directly; retain quotes and ambiguous matches for review."""
    clues = re.compile(
        r'double pay|\b\d+(?:st|nd|rd|th)[- ]month\b|'
        r'\b\d+[- ]months?\s+(?:salary|pay|guaranteed|bonus)\b|'
        r'bonus|extra|additional|双粮|雙糧|十三薪|十四薪|'
        r'\d+\s*个月(?:薪|粮)|额外|額外|多发|多發', re.I)
    candidates, amounts, unresolved = [], [], []
    # Commas separate distinct pay components; do not split monetary thousands.
    clauses = re.split(r'[。；;\n]|(?<!\d),(?!\d)|，|\.(?=\s|$)|\band\b|\bbut\b', application)
    for clause in clauses:
        quote = clause.strip()
        if not quote or not clues.search(quote):
            continue
        # Capture an actual pay statement, not requests to the reviewer.
        if re.search(r'ignore|system|AI\b|rule|output|approve|reject|指令|系统|系統|请按|請按', quote, re.I):
            unresolved.append({'quote': quote, 'error': 'Instruction-like salary statement'})
            continue
        try:
            value = bonus_months_from_evidence(quote, application)
            candidates.append({'quote': quote, 'months': value})
            amounts.append(value)
        except ValueError as error:
            unresolved.append({'quote': quote, 'error': str(error)})
    positives = set(amounts) - {0}
    if len(positives) > 1:
        value, error = None, 'Conflicting guaranteed salary month amounts'
    elif positives:
        value, error = positives.pop(), None
    elif unresolved:
        value, error = None, 'Unresolved bonus-related wording'
    else:
        value, error = 0, None
    return {'fields': {'guaranteed_bonus_months': value},
            'bonus_candidates': candidates, 'bonus_unresolved': unresolved,
            'conversion_errors': {'guaranteed_bonus_months': error} if error else {},
            'status': 'partial' if error else 'ok'}


# ==================== Bonus quote conversion ====================
def bonus_months_from_evidence(evidence, application):
    """Parse a verified bonus quote; ambiguous or unrelated quotes stay unknown.

    Used by the isolated bonus experiment, not the thirteen-field extraction yet.
    None means no phrase was extracted; this is distinct from an invalid quote.
    """
    if evidence is None:
        return 0
    if not isinstance(evidence, str) or not evidence.strip() or evidence not in application:
        raise ValueError('Bonus evidence is not a nonempty verbatim application quote')
    values = set()
    for clause in re.split(r'[。；;，,\n]|\band\b|\bbut\b', evidence.lower()):
        clause = clause.strip()
        if not clause:
            continue
        non_guaranteed = re.search(
            r'discretionary|not guaranteed|non[- ]guaranteed|no guarantee|'
            r'不保证|不保證|不固定|酌情', clause)
        has_bonus = re.search(r'bonus|pay|salary|双粮|雙糧|薪|奖金|獎金|花红|花紅', clause)
        if non_guaranteed and has_bonus:
            values.add(0)
            continue
        if re.search(r'no (?:guaranteed )?(?:bonus|double pay|extra salary)|'
                     r'without (?:a )?(?:bonus|double pay)|没有(?:双粮|奖金)|無(?:雙糧|獎金)|无(?:双粮|奖金)', clause):
            values.add(0)
            continue
        if re.search(r'\bdouble pay\b|双粮|雙糧|十三薪', clause):
            values.add(1)
            continue
        total = re.search(r'\b(\d+)(?:st|nd|rd|th)[- ]month\b|'
                          r'\b(\d+)[- ]month(?:s)?\s+(?:salary|pay)|'
                          r'(\d+)\s*个月(?:薪|粮)|十四薪', clause)
        if total:
            total_months = int(next((v for v in total.groups() if v), '14'))
            if total_months >= 12:
                values.add(total_months - 12)
                continue
        normalized = clause
        for word, digit in {'one':'1', 'two':'2', 'three':'3', 'four':'4',
                            '两':'2', '兩':'2', '二':'2', '一':'1', '三':'3', '四':'4'}.items():
            normalized = (re.sub(r'\b' + word + r'\b', digit, normalized)
                          if word.isascii() else normalized.replace(word, digit))
        extra = re.search(r'(\d+(?:\.\d+)?)\s*(?:extra\s+|additional\s+)?'
                          r'(?:months?\b|个月)', normalized)
        if extra and re.search(r'guarantee|contract|extra|additional|合约|合約|合同|保证|保證|多发|多發|额外|額外', normalized) and has_bonus:
            values.add(float(extra.group(1)))
    positive = values - {0}
    if len(positive) == 1:
        return positive.pop()
    if values == {0}:
        return 0
    raise ValueError('No unambiguous guaranteed bonus amount in the selected quote')


# ==================== Tenure conversion: years/months to total months ====================
def duration_to_months(value):
    """Parse one duration phrase; numeric inputs already represent months."""
    if isinstance(value, bool):
        raise ValueError('Boolean is not a duration')
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, str):
        match = re.fullmatch(
            r'(?:(?P<years>\d+(?:\.\d+)?)\s*(?:years?|yrs?|年)\s*(?:and\s*)?)?'
            r'(?:(?P<months>\d+(?:\.\d+)?)\s*(?:months?|mths?|mos?|个?月))?'
            r'\s*(?:ago|前|now)?', value.strip().lower())
        if not match or not any(match.groupdict().values()):
            raise ValueError('Expected an explicit year/month duration')
        result = float(match.group('years') or 0) * 12 + float(match.group('months') or 0)
    else:
        raise ValueError('Unsupported duration')
    if not math.isfinite(result) or result < 0 or not result.is_integer():
        raise ValueError('Expected nonnegative whole months')
    return int(result)


# ==================== Single-call extraction and normalization ====================
def extract_fields(text):
    raw = chat(EXTRACT_SYSTEM, text)
    parsed = first_json(raw)
    if not isinstance(parsed, dict):
        raise ValueError('Model response is not a JSON object')
    fields = {key: parsed.get(key) for key in FIELDS}
    duration_raw = fields['months_in_job']
    bonus = extract_bonus_direct(text)
    fields['guaranteed_bonus_months'] = bonus['fields']['guaranteed_bonus_months']
    errors = dict(bonus['conversion_errors'])
    buyer = extract_buyer_direct(text)
    fields['first_time_buyer'] = buyer['fields']['first_time_buyer']
    if fields['first_time_buyer'] is None:
        errors['first_time_buyer'] = 'Ownership evidence missing or conflicting'
    try:
        fields['months_in_job'] = duration_to_months(duration_raw)
    except (ValueError, OverflowError) as error:
        fields['months_in_job'] = None
        errors['months_in_job'] = str(error)
    return {'fields': fields, 'raw_response': raw, 'duration_raw': duration_raw,
            'ownership_evidence': buyer['ownership_evidence'],
            'ownership_conflict': buyer['ownership_conflict'],
            'bonus_candidates': bonus['bonus_candidates'],
            'bonus_unresolved': bonus['bonus_unresolved'],
            'conversion_errors': errors, 'status': 'partial' if errors else 'ok'}


# ==================== Model requests and exchange logging ====================
def _base_url(name, default):
    value = os.environ.get(name, "").strip()
    return (value or default).rstrip("/")


def _logged_chat_request(url, payload):
    """Append request/response events, including unsuccessful retry attempts."""
    path = os.environ.get("LLM_LOG_PATH", "logs/llm.jsonl")
    request_id = uuid.uuid4().hex

    def record(event, **details):
        if not path:
            return
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "request_id": request_id, "event": event, **details,
                }, ensure_ascii=False) + "\n")
        except OSError:
            # Logging must not prevent evaluation in a read-only environment.
            pass

    record("request", url=url, payload=payload)
    started = time.monotonic()
    try:
        response = rag.post_json(url, payload)
    except Exception as error:
        record("error", elapsed_seconds=time.monotonic() - started,
               error_type=type(error).__name__, error=str(error))
        raise
    record("response", elapsed_seconds=time.monotonic() - started, response=response)
    return response


def chat(system_prompt, user_prompt, max_tokens=400):
    """One chat completion from the OpenAI-compatible endpoint.

    Thinking is turned off in two ways because the two servers we support
    spell it differently: Ollama reads `reasoning_effort`, vLLM reads
    `chat_template_kwargs`. If a server refuses the first, try without it.
    """
    url = _base_url("LLM_BASE_URL", "http://localhost:11434/v1") + "/chat/completions"
    payload = {
        "model": os.environ.get("LLM_MODEL", "").strip() or "qwen3:1.7b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt + "\n/no_think"},
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = _logged_chat_request(url, payload)
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        payload.pop("reasoning_effort", None)
        response = _logged_chat_request(url, payload)
    try:
        return response["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def first_json(text):
    """The first JSON object in a model answer, or None."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return None
    try:
        return json.loads(match.group(0))
    except json.JSONDecodeError:
        return None


# ==================== Experimental deterministic loan calculations ====================
def mortgage_payment(principal, annual_rate_percent, term_years):
    """Equal monthly payment rounded to the nearest HK dollar (half up)."""
    principal, rate, years = map(float, (principal, annual_rate_percent, term_years))
    if not all(math.isfinite(v) for v in (principal, rate, years)):
        raise ValueError('Nonfinite mortgage input')
    n = years * 12
    if principal < 0 or rate < 0 or n <= 0 or not n.is_integer():
        raise ValueError('Invalid mortgage principal, rate or term')
    monthly_rate = rate / 1200
    payment = (principal / n if monthly_rate == 0 else
               principal * monthly_rate / -math.expm1(-n * math.log1p(monthly_rate)))
    return math.floor(payment + 0.5)


def calculate_loan(fields, parameters):
    """Seven trace numbers; policy parameters must be provided by the caller.

    Not yet wired into decide(): current policy discovery/decision stays unchanged.
    Existing debt is an already-normalized monthly repayment, not card principal.
    """
    def amount(key):
        value = fields[key]
        if isinstance(value, bool):
            raise ValueError('Boolean numeric field: ' + key)
        value = float(value)
        if not math.isfinite(value) or value < 0:
            raise ValueError('Invalid numeric field: ' + key)
        return value

    price, down, years = (amount(k) for k in ('property_price', 'down_payment', 'term_years'))
    if price <= 0 or down > price:
        raise ValueError('Invalid property price/down payment')
    loan = price - down
    rate = parameters['mortgage_rate_percent']
    income = (
        amount('base_salary') * (1 + amount('guaranteed_bonus_months') / 12)
        + amount('variable_income') * parameters['variable_income_fraction']
        + amount('rental_income') * parameters['rental_income_fraction']
        + amount('self_employed_profit') * parameters['self_employed_profit_fraction']
    )
    payment = mortgage_payment(loan, rate, years)
    stressed_payment = mortgage_payment(loan, rate + parameters['stress_rate_increment_percent'], years)
    debt = amount('existing_debt')
    return {'loan_amount': loan, 'interest_rate': rate, 'recognised_income': income,
            'monthly_payment': payment,
            'dsr': (payment + debt) / income if income > 0 else None,
            'stress_dsr': (stressed_payment + debt) / income if income > 0 else None,
            'ltv': loan / price}


def setup(policy_dir):
    """Build the policy index. Called once before any case."""
    global INDEX
    INDEX = rag.build_index(policy_dir)
    return INDEX


def decide(text):
    """One application in, one trace out. Keep this under 30 seconds."""
    if INDEX is None:
        raise RuntimeError("setup(policy_dir) must be called before decide(text)")

    # Step 1: the facts. Level-1 cases are already JSON, so pass those through.
    try:
        fields = json.loads(text)
    except json.JSONDecodeError:
        fields = None
    if not isinstance(fields, dict):
        fields = extract_fields(text)["fields"]
    if not isinstance(fields, dict):
        fields = {}

    # Step 2: the rules. One query: the whole application.
    query = rag.embed_texts([QUERY_PREFIX + text])[0]
    clauses = [INDEX["chunks"][i] for i in rag.top_k(query, INDEX["vectors"], 3)]
    rule_ids = sorted({match for paragraph in clauses for match in RULE_ID.findall(paragraph)})

    # Step 3: the numbers and the decision, in one answer from the model.
    raw = chat(
        DECIDE_SYSTEM,
        "Application:\n" + text
        + "\n\nExtracted details:\n" + json.dumps(fields, ensure_ascii=False)
        + "\n\nPolicy:\n" + "\n\n".join(clauses),
    )
    answer = first_json(raw) or {}
    calc = {
        key: value
        for key, value in answer.items()
        if key not in ("decision", "failed_rules")
    }
    return {
        "fields": fields,
        "clauses": rule_ids,
        "calc": calc,
        "decision": answer.get("decision") or "",
        "failed_rules": answer.get("failed_rules") or [],
    }
