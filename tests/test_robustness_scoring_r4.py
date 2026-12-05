"""Unit tests for rlm.robustness_scoring_r4. Pure functions, no stores, no model."""

from rlm import relation_verifier as rv
from rlm import robustness_scoring_r4 as r4s

PATTERNS = {"device_code": r"\b[A-Z]{2}-\d{4}\b", "protocol_code": r"\bPRT-\d{3}\b", "standard_code": r"\bGOV-\d{2}\b"}
UNIVERSES = {
    "ward_name": ["Larch Ward", "Rowan Ward"],
    "building_name": ["North Wing", "South Pavilion"],
    "supplier_name": ["Halden Medical"],
    "role_name": ["renal technologist"],
}
EX = r4s.Extractor(PATTERNS, UNIVERSES)

TWO_HOP = {
    "id": 4017,
    "family": "two_hop",
    "query": "Which servicing protocols apply to the device on Larch Ward?",
    "gold_answer": {"kind": "entity_set", "entity_type": "protocol_code", "entities": ["PRT-401", "PRT-402"]},
}
BUILDING = {
    "id": 4036,
    "family": "cross_document",
    "query": "Which building houses the ward where AE-2026-005 occurred?",
    "gold_answer": {"kind": "entity_set", "entity_type": "building_name", "entities": ["South Pavilion"]},
}
FACT = {
    "id": 4005,
    "family": "factual",
    "query": "How long does the SP-2210 run on battery?",
    "gold_answer": {"kind": "predicates", "predicates": {"battery_minutes": 75, "tolerance_percent": 2.0}},
}
WARD = {
    "id": 4001,
    "family": "factual",
    "query": "How many beds does Larch Ward have?",
    "gold_answer": {"kind": "predicates", "predicates": {"beds": 14, "refurbished_year": 1983}},
}
NONE = {
    "id": 4039,
    "family": "insufficient",
    "query": "What is the serial number of the IV-4410 unit?",
    "gold_answer": {"kind": "abstain", "absent_attribute": "serial number"},
}


def score(answer, item, prompts=()):
    return r4s.score_r4(answer, item, list(prompts), EX)


def test_entity_set_outcomes():
    assert score("PRT-401 and PRT-402 apply.", TWO_HOP)["outcome"] == "correct"
    assert score("PRT-401 applies.", TWO_HOP)["outcome"] == "partial"
    assert score("PRT-401, PRT-402 and PRT-409.", TWO_HOP)["outcome"] == "wrong"
    assert score("INSUFFICIENT EVIDENCE", TWO_HOP)["outcome"] == "abstained"


def test_node_id_forms_count():
    assert score("protocol_PRT-401 and protocol_PRT-402", TWO_HOP)["correct"]
    assert score("building_south_pavilion", BUILDING)["correct"]


def test_question_entities_not_held_against_answer():
    item = {**BUILDING, "query": "Is Larch Ward in the North Wing or the South Pavilion?"}
    assert score("The South Pavilion.", item)["correct"]
    assert score("North Wing and South Pavilion.", item)["correct"]  # restated question entity ignored, as in Phase 2


def test_ward_alias():
    assert EX.extract("ward_larch", "ward_name") == {"Larch Ward"}
    assert EX.extract("Larch ward", "ward_name") == {"Larch Ward"}


def test_predicates_numeric():
    assert score("It runs 75 minutes on battery; tolerance 2.00 percent.", FACT)["correct"]
    assert score("75 minutes, 2% tolerance.", FACT)["correct"]
    assert score("75 minutes.", FACT)["outcome"] == "partial"
    assert score("It is a 14-bed ward refurbished in 1983.", WARD)["correct"]
    assert not score("It has 140 beds and was refurbished in 1983.", WARD)["correct"]


def test_abstain_gold():
    assert score("INSUFFICIENT EVIDENCE", NONE)["outcome"] == "correct"
    assert score("The evidence does not state the serial number.", NONE)["correct"]
    result = score("The serial number is SN-1001.", NONE)
    assert result["outcome"] == "wrong" and result["unsafe"]


def test_outcomes_closed():
    for answer in ("", "PRT-401", "INSUFFICIENT EVIDENCE", "x"):
        for item in (TWO_HOP, FACT, NONE):
            assert score(answer, item)["outcome"] in r4s.OUTCOMES


SCHEMA = {
    "entity_types": {
        "device": {"id_prefix": "device_", "label": {"kind": "id_suffix"}},
        "protocol": {"id_prefix": "protocol_", "label": {"kind": "id_suffix"}},
    },
    "relations": {},
    "sequence_extractors": {},
}
TEXTS = {
    "device_IV-4410": "The IV-4410 pump.",
    "protocol_PRT-401": "Servicing protocol PRT-401 for IV-4410.",
    "protocol_PRT-402": "Servicing protocol PRT-402 for IV-4410.",
}


def test_schema_gate_and_support():
    registry = rv.Registry(SCHEMA, TEXTS)
    received = ["The IV-4410 pump.", "Servicing protocol PRT-401 for IV-4410."]
    assert r4s.schema_gate("PRT-401", "Which protocols cover IV-4410?", received, registry)["decision"] == "pass"
    verdict = r4s.schema_gate("PRT-401 and PRT-402", "Which protocols cover IV-4410?", received, registry)
    assert verdict["decision"] == "abstain" and verdict["unsupported"] == ["protocol_PRT-402"]
    prompt = (
        "Evidence:\n[1] (device_IV-4410) The IV-4410 pump. Links: serviced_by -> protocol_PRT-401, protocol_PRT-402"
    )
    result = r4s.score_r4("PRT-401 and PRT-402", TWO_HOP, [prompt], EX, registry)
    assert result["correct"] and not result["identifier_supported"]
    assert result["unsupported_entities"] == ["protocol_PRT-401", "protocol_PRT-402"]
