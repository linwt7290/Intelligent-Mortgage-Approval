"""The loan assistant. This file is yours to improve.

It is a complete system: `check.py` can run it as soon as you have filled in
`rag.py`. It is also deliberately weak. It extracts the facts with one
zero-shot prompt, retrieves three policy paragraphs with the whole application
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

import rag

FIELDS = rag.FIELDS

EXTRACT_SYSTEM = (
    "Extract the loan applicant's details as JSON with exactly these keys: "
    + ", ".join(FIELDS)
    + ". Money in HK dollars. Output only the JSON."
)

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


def _base_url(name, default):
    value = os.environ.get(name, "").strip()
    return (value or default).rstrip("/")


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
        response = rag.post_json(url, payload)
    except urllib.error.HTTPError as error:
        if error.code != 400:
            raise
        payload.pop("reasoning_effort", None)
        response = rag.post_json(url, payload)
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
        fields = first_json(chat(EXTRACT_SYSTEM, text))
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
