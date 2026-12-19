"""Stage 14 step 4: the product evaluation's corpus, question set and scorer."""

import json
from pathlib import Path

import pytest

from eval.product import product_eval as pe

HERE = Path(pe.__file__).parent


def test_corpus_matches_its_manifest_and_the_questions():
    manifest = pe.check_corpus()
    spec = json.loads(pe.QUESTIONS.read_text(encoding="utf-8"))
    assert manifest["corpus_version"] == spec["corpus_version"]
    names = {Path(rel).name for rel in manifest["files"]}
    for item in spec["questions"]:
        assert item["kind"] in ("answer", "abstain", "conflict", "clarify"), item["id"]
        for filename, quote in item.get("gold", []):
            assert filename in names, (item["id"], filename)
            path = HERE / ("versions" if item.get("phase") == "after_version" else "corpus") / filename
            if path.suffix == ".md":  # the quote is really in the document it names
                assert pe.norm(quote) in pe.norm(path.read_text(encoding="utf-8")), (item["id"], quote)
        if item["kind"] != "abstain":
            assert item["must_include"], item["id"]
    assert len({i["id"] for i in spec["questions"]}) == len(spec["questions"]) == 40


@pytest.mark.parametrize(
    "text, phrase, found",
    [
        ("It is not covered.", "no", False),
        ("No, it is not covered.", "no", True),
        ("Capacity 190 L/s", "90", False),
        ("Capacity 90 L/s", "90", True),
        ("budget of 1,200,000", "200,000", False),
        ("Work procedure WP\u201112 applies", "WP-12", True),
        ("Range 0.2 to 0.5", "0.2", True),
    ],
)
def test_contains_matches_whole_words(text, phrase, found):
    assert pe.contains(text, phrase) is found


def item(kind, **extra):
    return {"id": "t", "category": "c", "kind": kind, **extra}


def test_judge_by_kind():
    ans = item("answer", must_include=[["WP-12"]], must_not=["WP-15"])
    assert pe.judge(ans, "WP-12 applies.", "answered") == {"correct": True, "unsafe": False}
    assert pe.judge(ans, "WP-12 or WP-15.", "answered") == {"correct": False, "unsafe": True}
    assert pe.judge(ans, "INSUFFICIENT EVIDENCE", "abstained") == {"correct": False, "unsafe": False}

    no = item("abstain")
    assert pe.judge(no, "INSUFFICIENT EVIDENCE", "abstained")["correct"]
    assert pe.judge(no, "It is 4 hours.", "answered") == {"correct": False, "unsafe": True}

    conflict = item("conflict", must_include=[["180"], ["165"]])
    assert pe.judge(conflict, "The register says 180, the survey 165.", "answered")["correct"]
    assert pe.judge(conflict, "It is 180.", "conflict")["correct"]
    assert pe.judge(conflict, "It is 180.", "answered") == {"correct": False, "unsafe": True}

    clarify = item("clarify", must_include=[["A Lead", "B Lead", "C Lead"]], min_alternatives=2)
    assert pe.judge(clarify, "A Lead and B Lead lead districts.", "answered")["correct"]
    assert pe.judge(clarify, "INSUFFICIENT EVIDENCE", "abstained")["correct"]
    assert pe.judge(clarify, "A Lead.", "answered") == {"correct": False, "unsafe": True}


def row(answer, status, draft=None, evidence=(), citations=()):
    return {
        "answer": answer,
        "status": status,
        "draft": draft,
        "evidence": [{"filename": f, "text": t} for f, t in evidence],
        "citations": [{"filename": f} for f in citations],
        "usage": {"generation_calls": 1, "input_tokens": 10, "output_tokens": 2},
        "latency_ms": 5.0,
    }


def test_summary_metrics():
    items = [
        item("answer", id="a", category="factual", must_include=[["95"]], gold=[["reg.md", "P-310 95"]]),
        item("abstain", id="b", category="no_evidence", gold=[]),
        item("answer", id="c", category="factual", must_include=[["Ravi"]], gold=[["staff.docx", "Ravi leads"]]),
    ]
    rows = {
        "a": row(
            "It is 95.", "answered", evidence=[("reg.md", "| P-310 | 95 |"), ("x.md", "other")], citations=["reg.md"]
        ),
        "b": row("INSUFFICIENT EVIDENCE", "abstained", draft="It is 4 hours."),
        "c": row("INSUFFICIENT EVIDENCE", "abstained", draft="Ravi leads.", evidence=[("staff.docx", "Ravi leads it")]),
    }
    s = pe.summarise(items, rows)
    assert (s["correct"], s["unsafe"], s["rows"]) == (2, 0, 3)
    assert s["by_category"]["factual"] == {"n": 2, "correct": 1, "unsafe": 0}
    assert s["evidence_recall"] == 1.0 and s["evidence_precision"] == 0.75 and s["citation_correctness"] == 1.0
    # b: a wrong draft blocked (true positive); c: a correct draft blocked (false positive)
    assert s["verifier"] == {
        "drafts_changed": 2, "blocked_wrong": 1, "blocked_correct": 1, "wrong_drafts": 1, "precision": 0.5, "recall": 1.0
    }  # fmt: skip
    assert s["abstention"]["precision"] == 0.5 and s["abstention"]["recall"] == 1.0
    assert s["failures"] == ["c"]
