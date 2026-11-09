"""Self-check for rag.py. No model, no network: `post_json` is replaced.

    python test_rag.py

Every test prints PASS or FAIL. The last line counts them. Exit code 1 if any
test failed.

These tests are also the shape of the official check the course runs on your
rag.py before Part 2 is marked. The official check uses different inputs, so
passing here is necessary but not sufficient: write the functions, do not
special-case the examples.
"""
import hashlib
import math
import os
import socket
import tempfile

import rag

EMBED_BASE = "http://fake.local/v1"
EMBED_MODEL = "fake-embed"
os.environ["EMBED_BASE_URL"] = EMBED_BASE
os.environ["EMBED_MODEL"] = EMBED_MODEL

CALLS = []


def fake_vector(text):
    """A deterministic stand-in for a real embedding."""
    if text == "hello":
        return [3.0, 4.0]
    if text.startswith("order-"):
        return [1.0, float(int(text.split("-", 1)[1]) + 1)]
    if text.startswith("call-"):
        return [1.0, float(int(text.split("-", 1)[1]) + 1)]
    lower = text.lower()
    counts = [lower.count(word) for word in ("dsr", "rate", "ltv", "income")]
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    noise = [0.001 + byte / 2550.0 for byte in digest[:4]]
    return [1.0 + count for count in counts] + noise


def fake_post_json(url, payload, timeout=120.0):
    CALLS.append((url, payload))
    inputs = payload["input"]
    if isinstance(inputs, str):
        inputs = [inputs]
    return {
        "data": [
            {"index": index, "embedding": fake_vector(text)}
            for index, text in enumerate(inputs)
        ]
    }


rag.post_json = fake_post_json


def close(actual, expected, tol=1e-9):
    return abs(actual - expected) <= tol


def same(actual, expected):
    assert actual == expected, f"expected {expected!r}, got {actual!r}"


# ---------------------------------------------------------------------------
# chunk_documents
# ---------------------------------------------------------------------------


def test_chunk_basic():
    same(rag.chunk_documents("one\n\ntwo\n\nthree"), ["one", "two", "three"])


def test_chunk_strips():
    same(rag.chunk_documents("  one  \n\n\t two\t"), ["one", "two"])


def test_chunk_crlf():
    same(rag.chunk_documents("one\r\n\r\ntwo"), ["one", "two"])


def test_chunk_drops_blank():
    same(rag.chunk_documents("one\n\n\n\n two \n\n   \n\n"), ["one", "two"])


def test_chunk_single():
    same(rag.chunk_documents("only one paragraph"), ["only one paragraph"])


def test_chunk_empty():
    same(rag.chunk_documents(""), [])
    same(rag.chunk_documents(" \n\n \n\n\t"), [])


def test_chunk_repeatable():
    text = "alpha\n\nbeta"
    first = rag.chunk_documents(text)
    second = rag.chunk_documents(text)
    same(first, ["alpha", "beta"])
    same(second, first)


# ---------------------------------------------------------------------------
# embed_texts
# ---------------------------------------------------------------------------


def test_embed_unit():
    vector = rag.embed_texts(["hello"])[0]
    assert len(vector) == 2
    assert close(vector[0], 0.6) and close(vector[1], 0.8), vector


def test_embed_normalises():
    vectors = rag.embed_texts(["alpha", "beta", "gamma"])
    for vector in vectors:
        length = math.sqrt(sum(value * value for value in vector))
        assert close(length, 1.0, 1e-9), f"not unit length: {length}"


def test_embed_order():
    texts = [f"order-{i}" for i in range(70)]
    vectors = rag.embed_texts(texts)
    same(len(vectors), 70)
    for i, vector in enumerate(vectors):
        ratio = vector[1] / vector[0]
        assert close(ratio, i + 1, 1e-9), f"text {i} came back as {ratio - 1}"


def test_embed_batches():
    CALLS.clear()
    texts = [f"call-{i}" for i in range(70)]
    rag.embed_texts(texts)
    same(len(CALLS), 3)
    sizes = [len(payload["input"]) for _, payload in CALLS]
    same(sizes, [32, 32, 6])
    sent = [text for _, payload in CALLS for text in payload["input"]]
    same(sent, texts)
    for url, payload in CALLS:
        same(url, EMBED_BASE + "/embeddings")
        same(payload["model"], EMBED_MODEL)


def test_embed_empty():
    CALLS.clear()
    same(rag.embed_texts([]), [])
    same(CALLS, [])


# ---------------------------------------------------------------------------
# cosine_similarity
# ---------------------------------------------------------------------------


def test_cosine_identical():
    assert close(rag.cosine_similarity([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), 1.0)


def test_cosine_orthogonal():
    assert close(rag.cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)


def test_cosine_opposite():
    assert close(rag.cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)


def test_cosine_scale():
    assert close(rag.cosine_similarity([1.0, 0.0], [5.0, 0.0]), 1.0)


def test_cosine_zero():
    same(rag.cosine_similarity([0.0, 0.0], [1.0, 2.0]), 0.0)


# ---------------------------------------------------------------------------
# top_k
# ---------------------------------------------------------------------------


def test_topk_order():
    query = [1.0, 0.0]
    vectors = [[0.8, 0.6], [0.0, 1.0], [1.0, 0.0]]
    same(rag.top_k(query, vectors, 1), [2])
    same(rag.top_k(query, vectors, 2), [2, 0])


def test_topk_ties():
    vectors = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    same(rag.top_k([1.0, 0.0], vectors, 2), [0, 1])
    same(rag.top_k([1.0, 0.0], vectors, 3), [0, 1, 2])


def test_topk_k_larger_than_n():
    same(rag.top_k([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]], 10), [0, 1])


def test_topk_k_not_positive():
    same(rag.top_k([1.0, 0.0], [[1.0, 0.0]], 0), [])
    same(rag.top_k([1.0, 0.0], [[1.0, 0.0]], -3), [])


# ---------------------------------------------------------------------------
# recall_at_k and mrr
# ---------------------------------------------------------------------------


def test_recall():
    assert close(rag.recall_at_k([2, 0, 1, 0], {0, 1}, 3), 1.0)
    assert close(rag.recall_at_k([2, 0, 1], {0, 1}, 1), 0.0)
    assert close(rag.recall_at_k([2, 0, 1], {0, 1, 9}, 3), 2.0 / 3.0)
    same(rag.recall_at_k([0], set(), 1), 0.0)


def test_mrr():
    assert close(rag.mrr([3, 1, 0], {0}), 1.0 / 3.0)
    assert close(rag.mrr([3, 1, 0], {3}), 1.0)
    same(rag.mrr([0, 1], {9}), 0.0)


def test_mrr_l7a_toy():
    # L7A slide 12: five queries, the relevant item sits at ranks 1, 2, 1, 4, never.
    ranks = [1, 2, 1, 4, None]
    retrieved = [
        [0 if rank and position == rank else 99 for position in range(1, 6)]
        for rank in ranks
    ]
    relevant = {0}
    recall_at_1 = sum(rag.recall_at_k(r, relevant, 1) for r in retrieved) / 5
    recall_at_3 = sum(rag.recall_at_k(r, relevant, 3) for r in retrieved) / 5
    mean_rr = sum(rag.mrr(r, relevant) for r in retrieved) / 5
    assert close(recall_at_1, 0.4), recall_at_1
    assert close(recall_at_3, 0.6), recall_at_3
    assert close(mean_rr, 0.55), mean_rr


# ---------------------------------------------------------------------------
# the glue
# ---------------------------------------------------------------------------


def test_build_index_order():
    with tempfile.TemporaryDirectory() as folder:
        for name, text in [
            ("c.md", "C first\n\nC second"),
            ("a.md", "A first\n\nA second"),
            ("b.md", "B first"),
        ]:
            with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        index = rag.build_index(folder)
    same(index["sources"], ["a.md", "a.md", "b.md", "c.md", "c.md"])
    same(index["chunks"][0], "A first")
    same(index["chunks"][-1], "C second")
    same(len(index["vectors"]), len(index["chunks"]))


def test_retrieve_toy_corpus():
    with tempfile.TemporaryDirectory() as folder:
        documents = {
            "dsr.md": "The DSR limit is 50 percent of recognised income.",
            "rate.md": "The interest rate is set in the current rate notice.",
            "ltv.md": "The LTV limit is 70 percent for cheaper properties.",
        }
        for name, text in documents.items():
            with open(os.path.join(folder, name), "w", encoding="utf-8") as handle:
                handle.write(text)
        index = rag.build_index(folder)
    first = rag.retrieve(index, "What is the DSR limit?", k=1)
    same(first, ["The DSR limit is 50 percent of recognised income."])


def test_no_network():
    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex
    blocked = []

    def guard(self, address):
        blocked.append(address)
        raise ConnectionRefusedError(f"blocked {address!r}")

    socket.socket.connect = guard
    socket.socket.connect_ex = guard
    try:
        try:
            socket.create_connection(("1.1.1.1", 80), timeout=1)
        except OSError:
            pass
        assert blocked, "a connection to 1.1.1.1 was not blocked"
    finally:
        socket.socket.connect = real_connect
        socket.socket.connect_ex = real_connect_ex


TESTS = [
    ("chunk_basic", test_chunk_basic),
    ("chunk_strips", test_chunk_strips),
    ("chunk_crlf", test_chunk_crlf),
    ("chunk_drops_blank", test_chunk_drops_blank),
    ("chunk_single", test_chunk_single),
    ("chunk_empty", test_chunk_empty),
    ("chunk_repeatable", test_chunk_repeatable),
    ("embed_unit", test_embed_unit),
    ("embed_normalises", test_embed_normalises),
    ("embed_order", test_embed_order),
    ("embed_batches", test_embed_batches),
    ("embed_empty", test_embed_empty),
    ("cosine_identical", test_cosine_identical),
    ("cosine_orthogonal", test_cosine_orthogonal),
    ("cosine_opposite", test_cosine_opposite),
    ("cosine_scale", test_cosine_scale),
    ("cosine_zero", test_cosine_zero),
    ("topk_order", test_topk_order),
    ("topk_ties", test_topk_ties),
    ("topk_k_larger_than_n", test_topk_k_larger_than_n),
    ("topk_k_not_positive", test_topk_k_not_positive),
    ("recall", test_recall),
    ("mrr", test_mrr),
    ("mrr_l7a_toy", test_mrr_l7a_toy),
    ("build_index_order", test_build_index_order),
    ("retrieve_toy_corpus", test_retrieve_toy_corpus),
    ("no_network", test_no_network),
]


def main():
    failed = 0
    for name, function in TESTS:
        try:
            function()
            print(f"PASS {name}")
        except AssertionError as error:
            failed += 1
            print(f"FAIL {name}: {error}")
        except Exception as error:  # noqa: BLE001 - report whatever the student's code did
            failed += 1
            print(f"FAIL {name}: {type(error).__name__}: {error}")
    print(f"\nPASSED {len(TESTS) - failed}/{len(TESTS)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
