"""Unit tests for the R7/R8 components: relver-1.1, idx-1.0/1.1, amb-1.0, cf-1.0/1.1. Toy texts; no stores."""

from pathlib import Path

from rlm import ambiguity as amb
from rlm import conflict as cf10
from rlm import conflict_v11 as cf11
from rlm import id_retrieval as idx10
from rlm import id_retrieval_v11 as idx11
from rlm import relation_verifier_v11 as rv11

SCHEMA = rv11.load_schema(
    Path(__file__).resolve().parents[1] / "benchmark_corpora/meridian/robustness/relation_schema_v11.json"
)

TEXTS = {
    "equipment_TX-440": "The TX-440 traction inverter is fitted across the fleet.",
    "equipment_PD-90": "The PD-90 platform screen door controller is fitted across the fleet.",
    "procedure_MP-101": "Maintenance procedure MP-101: Inverter phase balance check. Applies to the TX-440 traction "
    "inverter. Scheduled every 90 days.",
    "procedure_MP-102": "Maintenance procedure MP-102: Gate driver replacement. Applies to the TX-440 traction inverter.",
    "procedure_MP-107": "Maintenance procedure MP-107: Door survey. Applies to the PD-90 platform screen door controller.",
    "incident_2026_01": "Service incident 2026/01 on 2026-01-04: trains were held at Harbour Row on the Azure Line "
    "for 11 minutes after a TX-440 traction inverter tripped.",
    "station_harbour_row": "Harbour Row is a terminus on the Azure Line with 3 platforms.",
    "line_azure": "The Azure Line runs from Harbour Row to Alder Vale. Headways are 5 minutes in the morning peak "
    "and 9 minutes in the evening off-peak.",
    "register_R001": "Service performance log, entry R001. In service incident 2026/01 trains were held for 18 minutes.",
    "register_R002": "Station facilities register, 2026 edition, entry R002. Harbour Row has 4 platforms.",
}
EDGES = {
    "equipment_TX-440": {"maintained_by": ["procedure_MP-101", "procedure_MP-102"]},
    "equipment_PD-90": {"maintained_by": ["procedure_MP-107"]},
    "procedure_MP-101": {"maintains": ["equipment_TX-440"]},
    "procedure_MP-102": {"maintains": ["equipment_TX-440"]},
    "procedure_MP-107": {"maintains": ["equipment_PD-90"]},
}


class ToyRetriever:
    name = "toy"

    def __init__(self, ranking):
        self.ranking = ranking

    def retrieve(self, query, top_k):
        return [{"node_id": n, "text": TEXTS[n]} for n in self.ranking[:top_k]]

    def fetch(self, node):
        return {"node_id": node, "text": TEXTS[node]} if node in TEXTS else None

    def relations(self, node):
        return EDGES.get(node, {})


def registry():
    return rv11.Registry(SCHEMA, TEXTS)


def verifier(retriever):
    return rv11.Verifier(SCHEMA, registry(), lambda n: TEXTS.get(n), retriever.relations)


def prompt(*nodes):
    lines = [f"[{i}] ({n}) {TEXTS[n]}" for i, n in enumerate(nodes, 1)]
    return "Question: q\nEvidence:\n" + "\n".join(lines) + "\nAnswer:"


# ------------------------------ relver-1.1 ---------------------------------


def test_aliases_resolve_titles():
    reg = registry()
    assert reg.mentions("the inverter phase balance check") == {"procedure_MP-101"}
    assert "equipment_TX-440" in reg.mentions("the traction inverter failed")
    assert reg.mentions("MP-101") == {"procedure_MP-101"}


def test_shared_aliases_are_dropped():
    texts = {**TEXTS, "procedure_MP-103": "Maintenance procedure MP-103: Door survey. Applies to the PD-90."}
    reg = rv11.Registry(SCHEMA, texts)
    assert "door survey" not in {a.lower() for a in reg.aliases.get("procedure_MP-107", [])}
    assert "procedure_MP-107" not in reg.mentions("the door survey")


def test_verify_answer_records_version():
    r = ToyRetriever(list(TEXTS))
    out = rv11.verify_answer(
        "MP-101 and MP-102.",
        "Which procedures maintain the TX-440?",
        [prompt("equipment_TX-440", "procedure_MP-101", "procedure_MP-102")],
        verifier(r),
    )
    assert out["verifier_version"] == "relver-1.1"


# ------------------------------ idx-1.0 / 1.1 ------------------------------


def test_idx_identity_without_identifier():
    base = ToyRetriever(["line_azure", "station_harbour_row"])
    wrapped = idx10.IdBoostRetriever(base, idx10.IdIndex(TEXTS))
    assert wrapped.retrieve("Which line serves the terminus?", 2) == base.retrieve("Which line serves the terminus?", 2)


def test_idx_adds_missing_defining_chunk_last():
    base = ToyRetriever(["line_azure", "station_harbour_row", "procedure_MP-107"])
    wrapped = idx10.IdBoostRetriever(base, idx10.IdIndex(TEXTS))
    got = wrapped.retrieve("What is the TX-440?", 3)
    assert [c["node_id"] for c in got] == ["line_azure", "station_harbour_row", "equipment_TX-440"]
    assert got[-1]["retrieved_by_id"] is True


def test_idx_keeps_present_chunk_in_place():
    base = ToyRetriever(["equipment_TX-440", "line_azure"])
    wrapped = idx10.IdBoostRetriever(base, idx10.IdIndex(TEXTS))
    assert wrapped.retrieve("TX-440 details", 2) == base.retrieve("TX-440 details", 2)


def test_idx11_numbered_reference():
    assert idx10.IdIndex(TEXTS).lookup("incident 2026/01") == []
    index = idx11.IdIndex(TEXTS)
    assert index.lookup("held in service incident 2026/01?") == ["incident_2026_01"]
    assert index.lookup("TX-440") == ["equipment_TX-440"]
    assert idx11.identifiers("dates 2026-01-04 and 1.5/2") == []


# ------------------------------ amb-1.0 ------------------------------------


def test_ambiguity_enumerates_unnamed_candidates():
    r = ToyRetriever(list(TEXTS))
    out = amb.check("MP-101 maintains it.", "Which procedure maintains the TX-440 traction inverter?", verifier(r), r)
    assert out["decision"] == "enumerate"
    assert out["candidates"] == {"procedure": ["procedure_MP-101", "procedure_MP-102"]}
    assert "More than one procedure" in out["final_answer"]


def test_ambiguity_keeps_complete_and_single_answers():
    r = ToyRetriever(list(TEXTS))
    v = verifier(r)
    assert amb.check("MP-101 and MP-102.", "Which procedure maintains the TX-440?", v, r)["decision"] == "keep"
    assert amb.check("MP-107.", "Which procedure maintains the PD-90?", v, r)["decision"] == "keep"
    assert amb.check("INSUFFICIENT EVIDENCE", "Which procedure maintains the TX-440?", v, r)["decision"] == "keep"


def test_ambiguity_ignores_unsupported_graph_edges():
    texts_edge = dict(EDGES)
    texts_edge["equipment_PD-90"] = {"maintained_by": ["procedure_MP-107", "procedure_MP-101"]}

    class Wrong(ToyRetriever):
        def relations(self, node):
            return texts_edge.get(node, {})

    r = Wrong(list(TEXTS))
    out = amb.check("MP-107.", "Which procedure maintains the PD-90?", verifier(r), r)
    assert out["decision"] == "keep"  # the PD-90 -> MP-101 edge has no text support


# ------------------------------ cf-1.0 / cf-1.1 ----------------------------


def test_quantities():
    assert cf10.quantities("held for 11 minutes, 3 platforms and a 14-bed ward") == [
        (11.0, "minute"),
        (3.0, "platform"),
        (14.0, "bed"),
    ]


def test_cf11_flags_cross_document_conflict():
    reg = registry()
    q = "For how many minutes were trains held in service incident 2026/01?"
    out = cf11.check("Trains were held for 18 minutes.", q, [prompt("register_R001", "incident_2026_01")], reg)
    assert out["decision"] == "flag"
    assert out["conflicts"]["minute"] == {"11": ["incident_2026_01"], "18": ["register_R001"]}
    assert out["final_answer"].startswith("CONFLICTING EVIDENCE")


def test_cf11_bare_statement_conflicts():
    out = cf11.check(
        "Harbour Row has 3 platforms.",
        "How many platforms does Harbour Row have?",
        [prompt("station_harbour_row", "register_R002")],
        registry(),
    )
    assert out["decision"] == "flag"


def test_cf11_ignores_two_attributes_in_one_document():
    q = "What are the Azure Line peak headways?"
    p = [prompt("line_azure")]
    assert cf10.check("5 minutes.", q, p, registry())["decision"] == "flag"  # the cf-1.0 false flag (D1)
    assert cf11.check("5 minutes.", q, p, registry())["decision"] == "keep"


def test_cf11_needs_shared_attribute():
    texts_ = dict(TEXTS)
    texts_["procedure_MP-102"] = (
        "Maintenance procedure MP-102: Gate driver replacement. The work takes about 40 minutes."
    )
    texts_["procedure_MP-101"] = (
        "Maintenance procedure MP-101: Inverter phase balance check. On battery the TX-440 runs for 75 minutes."
    )
    reg = rv11.Registry(SCHEMA, texts_)
    lines = [
        f"[1] (procedure_MP-101) {texts_['procedure_MP-101']}",
        f"[2] (procedure_MP-102) {texts_['procedure_MP-102']}",
    ]
    out = cf11.check(
        "It runs for 75 minutes on battery.",
        "How long does the TX-440 run on battery? MP-101 MP-102",
        ["Evidence:\n" + "\n".join(lines)],
        reg,
    )
    assert out["decision"] == "keep"


def test_cf_keeps_abstentions():
    out = cf11.check(
        "INSUFFICIENT EVIDENCE.",
        "How many platforms does Harbour Row have?",
        [prompt("station_harbour_row", "register_R002")],
        registry(),
    )
    assert out["decision"] == "keep"
