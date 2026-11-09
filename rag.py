"""Retrieval for the Harbourline Bank loan assistant.

Six functions below are yours. Each has a docstring that says exactly what it
must do; `test_rag.py` checks every one of them. The rest of the file is glue:
it talks to the embedding model and turns a folder of policy files into an
index. You do not need to change the glue, but you may read it.

The embedding model is reached through an OpenAI-compatible endpoint named by
the environment variables EMBED_BASE_URL and EMBED_MODEL, the same names on
your laptop (Ollama) and on the machine that runs the hidden test.
"""
import json
import math
import os
import re
import urllib.request

# The thirteen facts every trace must report.
FIELDS = [
    "age",
    "employment_type",
    "months_in_job",
    "base_salary",
    "guaranteed_bonus_months",
    "variable_income",
    "rental_income",
    "self_employed_profit",
    "existing_debt",
    "property_price",
    "down_payment",
    "term_years",
    "first_time_buyer",
]

# How many texts to send to the embedding endpoint in one request.
EMBED_BATCH = 32


def _env(name, default):
    value = os.environ.get(name, "").strip()
    return value or default


def post_json(url, payload, timeout=120.0):
    """POST `payload` as JSON and return the decoded JSON response.

    Provided for you. `test_rag.py` replaces this function with a fake, so the
    tests never touch the network.
    """
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# The six functions you write
# ---------------------------------------------------------------------------


def chunk_documents(text: str) -> list[str]:
    """Split one policy file into chunks.

    A chunk is one paragraph: the text between blank lines. A line ending may
    be "\\n" or "\\r\\n"; treat both as a line break. Strip whitespace from every
    chunk and drop the empty ones. Return the chunks in the order they appear.
    The input string must not be modified.

    Example: "  A  \\n\\n\\n B " -> ["A", "B"]
             "A\\r\\n\\r\\nB" -> ["A", "B"]

    Keep this simple: the starter system was measured with exactly this
    behaviour. If you want smarter chunking, pre-process the policy text in
    system.py instead.
    """
    text = text.replace("\r\n", "\n")
    paragraphs = re.split(r"\n[ \t]*\n", text)
    return [paragraph.strip() for paragraph in paragraphs if paragraph.strip()]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts with the model named by EMBED_MODEL.

    Send the texts to the endpoint `EMBED_BASE_URL + "/embeddings"` in batches
    of at most EMBED_BATCH, using the OpenAI shape:
        {"model": ..., "input": [...]}
    The response holds {"data": [{"embedding": [...], "index": i}, ...]}.

    Return one list of floats per input text, in the same order as `texts`.
    L2-normalise every vector (divide it by its Euclidean length) so that a
    dot product is a cosine. `texts == []` returns `[]` without any request.
    """
    if not texts:
        return []

    base_url = _env("EMBED_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    model = _env("EMBED_MODEL", "qwen3-embedding:0.6b")
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        batch = texts[start:start + EMBED_BATCH]
        response = post_json(
            base_url + "/embeddings", {"model": model, "input": batch}
        )
        items = sorted(response["data"], key=lambda item: item["index"])
        if [item["index"] for item in items] != list(range(len(batch))):
            raise ValueError("Embedding response indices do not match the input batch")
        for item in items:
            vector = [float(value) for value in item["embedding"]]
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append([value / norm for value in vector] if norm else vector)
    return vectors


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity of two vectors: dot(a, b) / (||a|| * ||b||).

    Return 0.0 if either vector has length zero. The result of a vector with
    itself is 1.0.
    """
    norm_a = math.sqrt(sum(value * value for value in a))
    norm_b = math.sqrt(sum(value * value for value in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    dot_product = sum(x * y for x, y in zip(a, b))
    return dot_product / (norm_a * norm_b)


def top_k(query: list[float], vectors: list[list[float]], k: int) -> list[int]:
    """Return the indices of the `k` vectors most similar to `query`.

    Highest cosine first. When two scores are equal, the smaller index comes
    first, so the result is deterministic. `k <= 0` returns []. If `k` is
    larger than the number of vectors, return every index.
    """
    if k <= 0:
        return []
    scores = [cosine_similarity(query, vector) for vector in vectors]
    indices = sorted(range(len(vectors)), key=lambda i: (-scores[i], i))
    return indices[:k]


def recall_at_k(retrieved: list[int], relevant: set[int], k: int) -> float:
    """Fraction of the relevant items that appear in the first `k` retrieved.

    Count each relevant item once, even if it was retrieved twice. Return 0.0
    when `relevant` is empty.
    """
    if not relevant or k <= 0:
        return 0.0
    hits = set(retrieved[:k]) & relevant
    return len(hits) / len(relevant)


def mrr(retrieved: list[int], relevant: set[int]) -> float:
    """Reciprocal rank of the first relevant item in `retrieved`.

    The first position is rank 1, so a hit there scores 1.0, a hit at rank 3
    scores 1/3, and no hit scores 0.0.
    """
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Glue: reading the policy folder, building the index, retrieving
# ---------------------------------------------------------------------------


def load_documents(policy_dir: str) -> list[dict]:
    """Read every `*.md` file in `policy_dir`, ordered by file name.

    Returns one dict per file: {"source": <file name>, "text": <contents>}.
    """
    documents = []
    for name in sorted(os.listdir(policy_dir)):
        if not name.endswith(".md"):
            continue
        path = os.path.join(policy_dir, name)
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as handle:
            documents.append({"source": name, "text": handle.read()})
    return documents


def build_index(policy_dir: str) -> dict:
    """Turn a policy folder into an index ready for `retrieve`.

    Chunk every document, keep the chunks and their source file names in the
    same order, and embed all chunks in one `embed_texts` call.

    Returns {"sources": [...], "chunks": [...], "vectors": [...]}.
    """
    sources = []
    chunks = []
    for document in load_documents(policy_dir):
        for chunk in chunk_documents(document["text"]):
            sources.append(document["source"])
            chunks.append(chunk)
    return {"sources": sources, "chunks": chunks, "vectors": embed_texts(chunks)}


def retrieve(index: dict, query: str, k: int = 3) -> list[str]:
    """Return the text of the `k` chunks closest to `query`."""
    if not index.get("chunks"):
        return []
    query_vector = embed_texts([query])[0]
    return [index["chunks"][i] for i in top_k(query_vector, index["vectors"], k)]
