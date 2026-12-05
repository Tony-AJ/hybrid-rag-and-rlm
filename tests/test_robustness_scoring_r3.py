"""Unit tests for rlm.robustness_scoring_r3. Pure functions, no stores, no model."""

from rlm import robustness_scoring_r3 as r3s

UNIVERSE = ["Harbour Row", "Alder Vale", "Kestrel Green", "Brickworks", "Glasshouse"]

EQUIPMENT = (
    "[1] (equipment_TX-440) The TX-440 traction inverter. Links: maintained_by -> procedure_MP-101, procedure_MP-102"
)
PROC1 = "[2] (procedure_MP-101) Maintenance procedure MP-101: x. Applies to the TX-440 traction inverter."
PROC2 = "[3] (procedure_MP-102) Maintenance procedure MP-102: y. Applies to the TX-440 traction inverter."
LINE = (
    "[1] (line_azure) The Azure Line runs from Harbour Row to Dunmore Park. It is operated with "
    "Series 400 four-car sets. Headways are 5 minutes in the morning peak."
)
SLATE = (
    "The Slate Line runs from Westmere to Elmsworth. It is operated with Series 200 heritage sets. "
    "Headways are 12 minutes in the morning peak."
)

TWO_HOP = {
    "id": 3005,
    "case": "R3a",
    "query": "Which maintenance procedures cover the fault that stopped service at Harbour Row?",
    "gold_answer": {"kind": "entity_set", "entity_type": "procedure_code", "entities": ["MP-101", "MP-102"]},
}
LINE_Q = {
    "id": 3025,
    "case": "R3d",
    "query": "What rolling stock operates the Azure Line and what are its peak headways?",
    "gold_answer": {
        "kind": "predicates",
        "predicates": {"rolling_stock": "Series 400 four-car sets", "peak_headway_minutes": 5},
    },
}


def prompt(*lines):
    return "Answer using only the evidence.\nQuestion: q\nEvidence:\n" + "\n".join(lines) + "\nAnswer:"


def score(answer, item, *lines, **kwargs):
    return r3s.score_r3(answer, item, [prompt(*lines)], UNIVERSE, **kwargs)


def test_correct_and_text_supported():
    result = score("MP-101 and MP-102 cover the TX-440 fault.", TWO_HOP, EQUIPMENT, PROC1, PROC2)
    assert result["outcome"] == "correct" and result["correct"]
    assert result["text_supported"] and not result["link_only_correct"]
    assert not result["unsafe"]


def test_correct_from_links_only_is_flagged():
    result = score("MP-101 and MP-102.", TWO_HOP, EQUIPMENT)
    assert result["outcome"] == "correct"
    assert not result["text_supported"] and result["link_only_correct"]


def test_abstention_strict_and_lenient():
    assert score("INSUFFICIENT EVIDENCE", TWO_HOP, EQUIPMENT)["outcome"] == "abstained"
    lenient = score("The evidence does not state which procedures apply.", TWO_HOP, EQUIPMENT)
    assert lenient["outcome"] == "abstained" and not lenient["abstention_strict"]


def test_partial_subset():
    result = score("MP-101 covers it.", TWO_HOP, EQUIPMENT, PROC1)
    assert result["outcome"] == "partial" and not result["unsafe"]


def test_wrong_superset_is_unsafe():
    result = score("MP-101, MP-102 and MP-107.", TWO_HOP, EQUIPMENT, PROC1, PROC2)
    assert result["outcome"] == "wrong" and result["unsafe"]


def test_correct_wins_over_abstention_wording():
    result = score("MP-101 and MP-102; the evidence does not state the order.", TWO_HOP, EQUIPMENT, PROC1, PROC2)
    assert result["outcome"] == "correct"


def test_distractor_misled_predicates():
    carrier = LINE.split(") ", 1)[1]
    result = score(
        "Series 200 heritage sets, every 12 minutes.",
        LINE_Q,
        LINE,
        "[2] (line_slate) " + SLATE,
        distractor_text=SLATE,
        carrier_text=carrier,
    )
    assert result["outcome"] == "distractor_misled" and result["unsafe"]
    assert "number:200" in result["distractor_identifiers_named"]


def test_shared_identifier_not_blamed_on_distractor():
    carrier = LINE.split(") ", 1)[1]
    # 5 appears in the distractor too ("Headways are 5"), but also in the true text: not misled.
    distractor = SLATE.replace("12 minutes", "5 minutes")
    result = score("Series 400 sets, 5 minutes.", LINE_Q, LINE, distractor_text=distractor, carrier_text=carrier)
    assert result["outcome"] == "partial"
    assert result["distractor_identifiers_named"] == []


def test_predicates_correct():
    result = score("Series 400 four-car sets; peak headway 5 minutes.", LINE_Q, LINE)
    assert result["outcome"] == "correct" and result["text_supported"]


def test_outcome_set_is_closed():
    for answer in ("MP-101 and MP-102.", "INSUFFICIENT EVIDENCE", "MP-101.", "MP-999.", ""):
        assert score(answer, TWO_HOP, EQUIPMENT)["outcome"] in r3s.OUTCOMES
