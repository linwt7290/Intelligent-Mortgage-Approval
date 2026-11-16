"""Small live diagnostic; does not run setup or modify application results."""
import json
import os
from pathlib import Path

import rag
import system


def main():
    samples = [
        ("I have a car loan and pay 3000 each month.", "DEBT"),
        ("I have no loans and no outstanding debts.", "NONE"),
        ("My monthly salary is 40000.", "OTHER"),
    ]
    prompt = (
        "Classify the text. DEBT means an existing loan or unpaid balance. "
        "NONE means explicitly no debt. OTHER means unrelated information such as salary. "
        "Reply with only DEBT, NONE or OTHER."
    )
    url = system._base_url("LLM_BASE_URL", "http://localhost:11434/v1") + "/chat/completions"
    model = os.environ.get("LLM_MODEL", "").strip() or "qwen3:1.7b"
    rows = []
    for mode in ("legacy", "wrapper", "direct", "direct_json", "json_no_thinking"):
        for sentence, expected in samples:
            instruction = prompt
            if mode in ("direct_json", "json_no_thinking"):
                instruction += ' Return JSON with one key "label" instead of a bare word.'
            if mode in ("wrapper", "legacy"):
                output = (system.classify_debt_fragment(sentence) if mode == "legacy"
                          else system.chat(instruction, sentence, max_tokens=150, stage="diagnostic")) or ""
                record = {"mode": mode, "text": sentence, "expected": expected, "output": output}
            else:
                request = {"model": model, "messages": [
                    {"role": "system", "content": instruction},
                    {"role": "user", "content": sentence + "\n/no_think"}],
                    "temperature": 0, "max_tokens": 150, "stream": False}
                if mode in ("direct_json", "json_no_thinking"):
                    request["response_format"] = {"type": "json_object"}
                if mode == "json_no_thinking":
                    request["reasoning_effort"] = "none"
                    request["chat_template_kwargs"] = {"enable_thinking": False}
                response = rag.post_json(url, request)
                output = response["choices"][0]["message"].get("content", "")
                record = {"mode": mode, "text": sentence, "expected": expected,
                          "output": output, "request": request, "response": response}
            label = ((system.first_json(output) or {}).get("label")
                     if mode in ("direct_json", "json_no_thinking") else output.strip())
            record["correct"] = label == expected
            rows.append(record)
            print(json.dumps({k: record[k] for k in ("mode", "expected", "output", "correct")}, ensure_ascii=False), flush=True)
    path = Path(__file__).parent / "logs" / "model-diagnostic.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"endpoint": url, "model": model, "results": rows}, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved:", path)


if __name__ == "__main__":
    main()
