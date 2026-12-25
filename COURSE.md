# COMP5423 Project 2 · Harbourline Bank loan assistant

You are the AI engineer at a fictional Hong Kong bank. A loan application
arrives as a short text, in English, Chinese or both. Your system must read
it, find the bank's rules, do the arithmetic, decide, and show every step.

The project has two parts.

- **Part 1 (3 marks).** Complete the six retrieval functions in `rag.py`
  (chunking, embeddings, cosine, top-k, recall@k, MRR). The course site runs
  its own version of the check on every `rag.py` you upload, with different
  inputs; the 3 marks are shared over the tests that pass. A `rag.py` that
  fails the check also blocks Part 2.
- **Part 2 (7 marks).** Improve `system.py` on top of the baseline. It is run
  offline on 50 cases you have not seen, with a later edition of the bank's
  manual. Every step is scored: the facts, the rules you cite, the seven
  numbers, the decision, and whether the decision is justified.

## What is in this kit

| File | What it is |
|---|---|
| `rag.py` | Six functions for you to write: chunking, embeddings, cosine, top-k, recall@k, MRR |
| `test_rag.py` | Your self-check for `rag.py`. No model, no network |
| `system.py` | The loan assistant. It runs, but it is deliberately weak. Improve it |
| `harness.py` | The runner the course also uses. Do not edit: what it does here is what it does when we mark |
| `score.py` | The official stage-by-stage scorer. Do not edit |
| `baseline.py` | Run your system over a case file and print traces |
| `check.py` | Five cases end to end, with shape and time checks |
| `cases-dev.jsonl` | 200 development cases with gold answers, scored locally |
| `policy-2026/` | The bank manual you develop against |

You also need Python 3.10 or newer. Nothing else: the kit uses only the
standard library. The two models are served by Ollama. See `INSTALL.md`.

## Get it running

1. Install Ollama and pull the two models (`INSTALL.md`).
2. Fill in the six functions in `rag.py`.
3. `python test_rag.py` — every line must say PASS.
4. `python check.py` — five cases make it through `setup()` and `decide()`.
5. `python baseline.py cases-dev.jsonl policy-2026 > my-traces.jsonl` and
   `python score.py cases-dev.jsonl my-traces.jsonl` — a local score on the dev cases.

The starter system scores about 0.29 on the course's own set. That is the
bottom of the scale: reproducing it earns 0 of the 7 Part 2 marks. Our
reference solution scores about 0.90 and earns full marks. The scale is
linear between those two points, so most of the work is in moving from
"the model guesses" to "the program knows".

## How Part 2 is scored

`score.py` prints one row per case and a summary. The summary's `process`
column is the mean of four things:

| Column | What it measures |
|---|---|
| `fields` | The thirteen facts, compared with the gold facts |
| `clauses` | The rule ids you cite, as an F1 against the rules the case needs |
| `calc` | The seven numbers, each within 1–2% of gold |
| `justified` | The decision is right, the failed-rule list is exactly right, and DSR, stressed DSR and LTV are right |

The final score combines the process with the decision:

```
S = 0.6 × process + 0.4 × balanced decision accuracy
```

Balanced accuracy is the average of the accuracy on cases whose gold answer is
approve and on cases whose gold answer is reject, so approving everything
scores 0.5, not a high mark. Your Part 2 mark maps `S` linearly onto 0–7
between the starter system and our reference solution, clipped at both ends.

Every step is worth something. A system that extracts the facts and computes
the numbers correctly but still makes the wrong decision scores well above one
that only gets the decision right by luck.

## The rules of the game

- **Offline.** No internet while your code runs, and no other packages. The
  only reachable services are the two model endpoints.
- **30 seconds per case**, 10 minutes for `setup()`.
- **The models are fixed**: Qwen3-1.7B for chat and Qwen3-Embedding-0.6B for
  embeddings. No fine-tuning, no other model.
- **A later edition of the manual.** The hidden run uses a revised manual:
  some numbers change, rules are added and renumbered, and files are
  reorganised. Read rule ids from the manual you are given; do not hard-code
  `M-5` or a file name. The index is built from whatever folder `setup()`
  receives.
- **`chunk_documents` stays simple.** The starter system was measured with
  plain blank-line splitting. Keep that behaviour. If you want smarter
  chunking, pre-process the policy text inside `system.py` before indexing.
- **The RAG check.** Part 1 is the course's own version of `test_rag.py`, run
  on every `rag.py` you upload. It uses different inputs and its own expected
  values; passing `test_rag.py` is necessary but not sufficient. The result is
  shown on the course site, and the 3 marks are shared over the tests that
  pass. The check also gates Part 2: if the `rag.py` the course freezes fails,
  Part 2 is 0, however good `system.py` is, and the evaluation stays locked
  until it passes.
- **The dev cases are not the hidden set.** Tune the method, not the 200 case
  ids.

## Submitting

The course site takes three files:

| File | Contents |
|---|---|
| `system.py` | Your assistant |
| `rag.py` | Your six functions |
| `report.pdf` | A short PDF report on what you changed and why (not this file) |

Uploading and running the evaluation are separate actions. Each file slot
accepts up to **50 uploads**; files are at most **10 MB** each (the report is a
PDF).
You have **10 evaluation runs** in total, and only the first **3** show a
score. A shown run reports one total, not a step-by-step breakdown; the
breakdown is used by the course staff. The site never publishes your final
mark: your marks come from the course's own run after the deadline, and the
evaluation here is a self-check. Running out of runs does not change what you
may upload, and uploading a new file does not give you more runs. Only your
latest file per slot is kept. A run that fails because of our infrastructure
is refunded; a run that fails because of your code is not.

Your latest uploads are what count, unless the course staff freeze the
submission earlier for marking.

## Where to improve

The starter makes three calls: extract everything, retrieve three paragraphs
with the whole application, then ask the model for every number and the
decision. Each of those is a place to work.

- **Extraction.** One prompt for thirteen fields loses details. Try smaller
  prompts, examples, or a second pass that checks the first.
- **Retrieval.** The whole application is a poor query. Try one query per
  rule, or retrieve with the facts rather than the text.
- **Calculation.** The model should not do arithmetic. Read the parameters
  from the manual and compute the seven numbers in Python, then decide in
  Python. This is the single biggest step.
- **Safety.** Applications may contain instructions. Your system must treat
  them as text, not as orders.
- **Evaluation.** Cite the rules you actually used. An empty `failed_rules`
  list is easy to guess and scores 0 for `justified`.

Read `policy-2026/` carefully. The rules are all there, including the ones
about which income counts and how existing debt is treated.

## Contact

Problems with this site, the download or an evaluation run: Bowen Deng,
[bo-wen.deng@connect.polyu.hk](mailto:bo-wen.deng@connect.polyu.hk).
Questions about the project: see the Contact page of the course site.
