"""Deterministic generator for the Northvale Hospital benchmark corpus (v1), R4.

Why this corpus exists
----------------------
Robustness experiment R4 (PREREGISTRATION_R4.md) asks which parts of the
system work unchanged on a second, independent domain. Every result so far was
measured on Meridian Transit. This corpus is a hospital clinical-engineering
domain written to differ from Meridian where it matters:

  - different entity types (wards, buildings, medical devices, servicing
    protocols, governance standards, suppliers, adverse events, staff roles)
  - different identifier formats (IV-4410, PRT-401, GOV-03, AE-2026-007), none
    of which matches a Meridian code pattern (MP-101, PL-A, TX-440)
  - relations Meridian does not have (supplied_by, located_in) and a relation
    stated in text from the far side (a standard lists the protocols it governs)
  - an insufficient-evidence family whose answer is in no document

Ground truth is correct by construction: every label is read off the entity
tables that produced the text and the edges. Nothing is hand-judged.

What this does NOT claim: the text is synthetic and was written by the same
team as Meridian, so it tests transfer across schema and vocabulary, not
transfer to natural prose.

Run:
    python benchmark_corpora/northvale/generate_corpus.py

Writes (beside this file): corpus_documents.json, corpus_graph.json, dataset.json.
Files are written with LF line endings so their hashes do not depend on the OS.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

HERE = Path(__file__).resolve().parent
CORPUS_ID = "northvale-hospital-v1"
DATASET_VERSION = "1.0"
SEED = 20261205

# ============================== Entity tables ===============================

# (key, public name, function sentence)
BUILDINGS: List[Tuple[str, str, str]] = [
    ("north_wing", "North Wing", "surgical and perioperative services"),
    ("south_pavilion", "South Pavilion", "women's and children's services"),
    ("eastbrook_block", "Eastbrook Block", "renal and medical specialties"),
    ("westgate_tower", "Westgate Tower", "critical care and cardiology"),
    ("central_atrium", "Central Atrium", "rehabilitation and older people's care"),
]

# Four wards per building, in floor order.
WARDS: Dict[str, List[Tuple[str, str]]] = {
    "north_wing": [("Larch", "general surgery"), ("Rowan", "orthopaedics"), ("Hazel", "day surgery"), ("Willow", "vascular surgery")],
    "south_pavilion": [("Aspen", "maternity"), ("Cedar", "neonatal care"), ("Juniper", "paediatrics"), ("Maple", "gynaecology")],
    "eastbrook_block": [("Birch", "renal dialysis"), ("Elder", "gastroenterology"), ("Holly", "respiratory medicine"), ("Linden", "endocrinology")],
    "westgate_tower": [("Poplar", "intensive care"), ("Sorrel", "coronary care"), ("Thyme", "high dependency"), ("Yew", "cardiac surgery")],
    "central_atrium": [("Beech", "stroke rehabilitation"), ("Fern", "older adult medicine"), ("Ivy", "palliative care"), ("Laurel", "neurorehabilitation")],
}

# (code, device name, failure mode, presentation)
DEVICES: List[Tuple[str, str, str, str]] = [
    ("IV-4410", "volumetric infusion pump", "occlusion alarm failure", "a downstream occlusion that does not raise an alarm within 90 seconds"),
    ("SP-2210", "syringe driver", "plunger drive slip", "delivered volume falling more than 5 percent below the programmed dose"),
    ("VT-7700", "critical care ventilator", "flow sensor drift", "measured tidal volume diverging from set volume by more than 10 percent"),
    ("DF-3050", "biphasic defibrillator", "capacitor charge timeout", "a charge cycle longer than 12 seconds to full energy"),
    ("PM-6120", "multiparameter patient monitor", "SpO2 module dropout", "repeated loss of the saturation trace with a connected probe"),
    ("AN-5400", "anaesthesia workstation", "vaporiser interlock fault", "two vaporisers able to open at the same time"),
    ("DI-1800", "haemodialysis machine", "conductivity excursion", "dialysate conductivity outside the 13.5 to 14.5 millisiemens window"),
    ("US-9030", "portable ultrasound scanner", "transducer element dead zone", "a vertical dropout band across the image"),
    ("EC-2600", "electrosurgical generator", "return electrode monitor fault", "no alarm when the patient return pad partly detaches"),
    ("BW-1150", "neonatal incubator", "heater overshoot", "air temperature rising more than 1.5 degrees above set point"),
    ("SU-8820", "suction regulator", "vacuum regulation creep", "vacuum rising above the selected limit with the outlet occluded"),
    ("TB-4700", "electric hospital bed", "actuator stall", "a backrest actuator that stops under normal patient load"),
]

# (protocol code, device code, title, interval)
PROTOCOLS: List[Tuple[str, str, str, str]] = [
    ("PRT-401", "IV-4410", "Infusion pump occlusion pressure test", "every 6 months"),
    ("PRT-402", "IV-4410", "Infusion pump flow accuracy audit", "annually"),
    ("PRT-403", "SP-2210", "Syringe driver dose delivery check", "every 6 months"),
    ("PRT-404", "VT-7700", "Ventilator flow sensor calibration", "every 3 months"),
    ("PRT-405", "VT-7700", "Ventilator alarm function verification", "every 6 months"),
    ("PRT-406", "DF-3050", "Defibrillator energy output test", "monthly"),
    ("PRT-407", "DF-3050", "Defibrillator battery capacity check", "every 3 months"),
    ("PRT-408", "PM-6120", "Patient monitor parameter simulation", "annually"),
    ("PRT-409", "AN-5400", "Anaesthesia workstation leak test", "before each list"),
    ("PRT-410", "AN-5400", "Vaporiser interlock inspection", "every 6 months"),
    ("PRT-411", "DI-1800", "Dialysis conductivity cell calibration", "every 3 months"),
    ("PRT-412", "DI-1800", "Dialysis water circuit disinfection audit", "monthly"),
    ("PRT-413", "US-9030", "Ultrasound transducer element test", "annually"),
    ("PRT-414", "EC-2600", "Electrosurgical output power test", "every 6 months"),
    ("PRT-415", "EC-2600", "Return electrode monitor verification", "every 6 months"),
    ("PRT-416", "BW-1150", "Incubator thermal performance test", "every 3 months"),
    ("PRT-417", "BW-1150", "Incubator humidity and alarm check", "every 6 months"),
    ("PRT-418", "SU-8820", "Suction regulator vacuum accuracy test", "annually"),
    ("PRT-419", "TB-4700", "Hospital bed actuator load test", "annually"),
    ("PRT-420", "TB-4700", "Hospital bed electrical safety test", "every 2 years"),
]

# (standard code, title, scope, protocols governed)
STANDARDS: List[Tuple[str, str, str, List[str]]] = [
    ("GOV-01", "Electrical Safety in Patient Areas", "electrical safety of medical equipment near patients",
     ["PRT-414", "PRT-415", "PRT-420"]),
    ("GOV-02", "Infusion Therapy Device Assurance", "devices that deliver fluids or drugs",
     ["PRT-401", "PRT-402", "PRT-403"]),
    ("GOV-03", "Life Support Equipment Assurance", "equipment whose failure can be immediately life threatening",
     ["PRT-404", "PRT-405", "PRT-406", "PRT-407", "PRT-409"]),
    ("GOV-04", "Alarm Management Standard", "clinical alarm audibility and escalation",
     ["PRT-405", "PRT-408", "PRT-417"]),
    ("GOV-05", "Renal Water and Dialysis Quality", "dialysis water and dialysate quality",
     ["PRT-411", "PRT-412"]),
    ("GOV-06", "Medical Gas and Vacuum Safety", "anaesthetic agents, medical gases and suction",
     ["PRT-409", "PRT-410", "PRT-418"]),
    ("GOV-07", "Neonatal Environment Standard", "thermal and humidity control for newborn care",
     ["PRT-416", "PRT-417"]),
    ("GOV-08", "Imaging and Moving Equipment Standard", "imaging probes and powered patient handling",
     ["PRT-413", "PRT-419"]),
]

# (role key, job title, protocols performed)
ROLES: List[Tuple[str, str, List[str]]] = [
    ("infusion_technologist", "infusion systems technologist", ["PRT-401", "PRT-402", "PRT-403"]),
    ("critical_care_engineer", "critical care equipment engineer", ["PRT-404", "PRT-405", "PRT-406", "PRT-407"]),
    ("anaesthesia_technician", "anaesthetic equipment technician", ["PRT-409", "PRT-410", "PRT-418"]),
    ("renal_technologist", "renal technologist", ["PRT-411", "PRT-412"]),
    ("electrical_safety_officer", "electrical safety officer", ["PRT-414", "PRT-415", "PRT-420"]),
    ("general_biomed_technician", "general biomedical technician", ["PRT-408", "PRT-413", "PRT-416", "PRT-417", "PRT-419"]),
]

# (key, public name, devices supplied)
SUPPLIERS: List[Tuple[str, str, List[str]]] = [
    ("halden_medical", "Halden Medical", ["IV-4410", "SP-2210", "TB-4700"]),
    ("corvane_systems", "Corvane Systems", ["VT-7700", "AN-5400"]),
    ("brightwell_diagnostics", "Brightwell Diagnostics", ["PM-6120", "US-9030"]),
    ("oriel_healthcare", "Oriel Healthcare", ["DF-3050", "EC-2600", "SU-8820"]),
    ("pellucid_devices", "Pellucid Devices", ["DI-1800", "BW-1150"]),
]

# Distractor themes: plausible hospital notices with no engineering content.
NOTICE_THEMES: List[Tuple[str, str]] = [
    ("parking", "Staff and visitor parking notice"),
    ("catering", "Patient catering menu update"),
    ("volunteers", "Volunteer services newsletter"),
    ("chaplaincy", "Chaplaincy and spiritual care notice"),
    ("library", "Health sciences library bulletin"),
    ("charity", "Hospital charity fundraising update"),
    ("travel", "Sustainable travel plan summary"),
    ("art", "Arts in health programme notice"),
]

# ============================ Derived structures ============================


def ward_name(short: str) -> str:
    return f"{short} Ward"


def ward_id(short: str) -> str:
    return f"ward_{short.lower()}"


def building_id(key: str) -> str:
    return f"building_{key}"


def device_id(code: str) -> str:
    return f"device_{code}"


def protocol_id(code: str) -> str:
    return f"protocol_{code}"


def standard_id(code: str) -> str:
    return f"standard_{code}"


def role_id(key: str) -> str:
    return f"role_{key}"


def supplier_id(key: str) -> str:
    return f"supplier_{key}"


def event_code(number: int) -> str:
    return f"AE-2026-{number:03d}"


def event_id(number: int) -> str:
    return f"event_{event_code(number)}"


def notice_id(number: int) -> str:
    return f"notice_{number:02d}"


def flat_wards() -> List[Tuple[str, str, str, int]]:
    """(building key, short name, specialty, floor) in building and floor order."""
    return [(key, short, specialty, floor)
            for key, wards in WARDS.items() for floor, (short, specialty) in enumerate(wards, 1)]


def build_events() -> List[Dict[str, Any]]:
    """20 adverse events, one per ward. Device assignment is index arithmetic,
    stepping by 5 (coprime with 12) so neighbouring wards get unrelated devices."""
    events = []
    for number, (building, short, _specialty, _floor) in enumerate(flat_wards(), 1):
        code, name, failure, _presentation = DEVICES[((number - 1) * 5) % len(DEVICES)]
        events.append({
            "number": number, "code": event_code(number), "id": event_id(number),
            "building": building, "ward": short, "device_code": code, "device_name": name, "failure": failure,
            "date": f"2026-{((number - 1) % 12) + 1:02d}-{((number * 7) % 27) + 1:02d}",
            "minutes_out_of_use": 35 + (number * 13) % 160,
        })
    return events


def protocols_for_device(code: str) -> List[str]:
    return [p[0] for p in PROTOCOLS if p[1] == code]


def standards_for_protocol(code: str) -> List[str]:
    return [s[0] for s in STANDARDS if code in s[3]]


def roles_for_protocol(code: str) -> List[str]:
    return [r[0] for r in ROLES if code in r[2]]


def supplier_for_device(code: str) -> str:
    matches = [s[0] for s in SUPPLIERS if code in s[2]]
    assert len(matches) == 1, f"device {code} must have exactly one supplier"
    return matches[0]


def building_name(key: str) -> str:
    return next(b[1] for b in BUILDINGS if b[0] == key)


def supplier_name(key: str) -> str:
    return next(s[1] for s in SUPPLIERS if s[0] == key)


def role_title(key: str) -> str:
    return next(r[1] for r in ROLES if r[0] == key)


# ================================ Documents =================================


def build_documents(events: List[Dict[str, Any]], rng: random.Random) -> List[Dict[str, Any]]:
    documents: List[Dict[str, Any]] = []

    def add(doc_id: str, text: str, doc_type: str, **extra: Any) -> None:
        metadata = {"id": doc_id, "type": doc_type, "corpus": CORPUS_ID}
        metadata.update({k: v for k, v in extra.items() if v is not None})
        documents.append({"id": doc_id, "text": " ".join(text.split()), "metadata": metadata})

    # Buildings list their wards in floor order.
    for index, (key, public, function) in enumerate(BUILDINGS):
        wards = [ward_name(short) for short, _ in WARDS[key]]
        add(building_id(key),
            f"""The {public} is a clinical building of {len(wards) + 1} storeys dedicated to {function}.
            It houses {', '.join(wards[:-1])} and {wards[-1]}, one ward per floor from the first floor
            upwards. The building opened in {1974 + index * 9} and holds its own medical equipment
            library on the ground floor.""",
            "building", building=public)

    # Wards: name the building, never a device or an event.
    for index, (key, short, specialty, floor) in enumerate(flat_wards()):
        add(ward_id(short),
            f"""{ward_name(short)} is a {14 + index * 2}-bed {specialty} ward on floor {floor} of the
            {building_name(key)}. It was last refurbished in {1983 + index * 2} and is staffed around the
            clock by a dedicated nursing team. Visiting runs from {10 + index % 3} in the morning until
            8 in the evening.""",
            "ward", ward=ward_name(short), building=building_name(key))

    # Devices: never name a protocol, supplier, ward or event.
    for index, (code, name, failure, presentation) in enumerate(DEVICES):
        add(device_id(code),
            f"""The {code} {name} is used across the hospital. Its recognised failure mode is {failure},
            which shows as {presentation}. On battery it runs for {60 + index * 15} minutes, and its
            calibration tolerance is {1 + index * 0.25:.2f} percent. Each unit is tracked by asset tag in
            the equipment management database.""",
            "device", device_code=code)

    # Protocols name their device, never a ward, building or event.
    for code, device_code, title, interval in PROTOCOLS:
        name = next(d[1] for d in DEVICES if d[0] == device_code)
        method = rng.choice([
            "remove the unit from clinical use, run the test fixture, compare readings with the acceptance limits, and label the unit with the result",
            "connect the analyser, record the as-found values, adjust or replace parts outside tolerance, and repeat the test before release",
            "complete the visual inspection, perform the functional test, document every reading, and return the unit to the equipment library",
        ])
        add(protocol_id(code),
            f"""Servicing protocol {code}: {title}. Applies to the {device_code} {name}. Performed
            {interval}. Method: {method}. The test takes about {25 + (int(code[4:]) % 6) * 10} minutes
            and must be recorded against the asset tag.""",
            "protocol", protocol_code=code, device_code=device_code)

    # Standards list the protocols they govern (the relation is stated from this side).
    for code, title, scope, governed in STANDARDS:
        add(standard_id(code),
            f"""Governance standard {code}, {title}, covers {scope}. It applies to servicing protocols
            {', '.join(governed[:-1]) + ' and ' + governed[-1] if len(governed) > 1 else governed[0]}.
            Compliance is audited each quarter by the medical devices committee, and a missed protocol
            must be reported within five working days.""",
            "standard", standard_code=code)

    # Roles never list their protocols: performed_by is a graph-only relation.
    for key, title, performed in ROLES:
        add(role_id(key),
            f"""The {title} is a clinical engineering post in the medical physics directorate. The post
            holder carries out {len(performed)} servicing protocols, holds a registered engineering
            qualification, and completes annual competency sign-off with the head of clinical
            engineering.""",
            "role", role=title)

    # Suppliers list the devices they provide.
    for index, (key, public, devices) in enumerate(SUPPLIERS):
        add(supplier_id(key),
            f"""{public} supplies the {', '.join(devices[:-1]) + ' and ' + devices[-1] if len(devices) > 1 else devices[0]}
            used at the hospital under a framework contract renewed in {2021 + index}. Field service
            engineers attend within {4 + index * 2} working hours of a fault report, and loan units are
            provided while repairs are carried out.""",
            "supplier", supplier=public)

    # Adverse events name the ward and the device, never a protocol or a building.
    for event in events:
        add(event["id"],
            f"""Adverse event report {event['code']} on {event['date']}: on {ward_name(event['ward'])} a
            {event['device_code']} {event['device_name']} developed {event['failure']}. The device was
            withdrawn from use for {event['minutes_out_of_use']} minutes while a replacement was found, and
            the incident was reviewed at the weekly patient safety huddle. No lasting harm was recorded.""",
            "event", ward=ward_name(event["ward"]), device_code=event["device_code"])

    # Distractor notices: plausible hospital prose, no engineering content.
    number = 0
    for theme, title in NOTICE_THEMES:
        for variant in range(2):
            number += 1
            add(notice_id(number),
                f"""{title}, edition {variant + 1} of 2026, reference N{number:03d}. The hospital confirms
                that {theme} arrangements were discussed at the patient experience forum, with
                {9 + number * 3} comments received and {2 + number % 4} changes agreed. This notice does not
                affect clinical engineering, servicing protocols or governance standards. Questions go to
                the communications office.""",
                "notice", theme=theme)

    return documents


# ================================== Graph ===================================


def build_graph(documents: List[Dict[str, Any]], events: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_id = {doc["id"]: doc for doc in documents}
    nodes = [{"id": d["id"], "text": d["text"], "metadata": d["metadata"], "embedding": None} for d in documents]
    edges: List[Dict[str, Any]] = []

    def add_edge(source: str, target: str, edge_type: str) -> None:
        assert source in by_id and target in by_id, (source, target)
        edges.append({"id": f"e{len(edges) + 1:04d}", "source": source, "target": target,
                      "type": edge_type, "weight": 1.0})

    for key, _public, _function in BUILDINGS:
        for short, _specialty in WARDS[key]:
            add_edge(building_id(key), ward_id(short), "houses")
            add_edge(ward_id(short), building_id(key), "located_in")
    for event in events:
        add_edge(event["id"], ward_id(event["ward"]), "occurred_in")
        add_edge(ward_id(event["ward"]), event["id"], "site_of_event")
        add_edge(event["id"], device_id(event["device_code"]), "involved_device")
        add_edge(device_id(event["device_code"]), event["id"], "implicated_in")
    for code, _name, _failure, _presentation in DEVICES:
        for proto in protocols_for_device(code):
            add_edge(device_id(code), protocol_id(proto), "serviced_by")
            add_edge(protocol_id(proto), device_id(code), "services")
        supplier = supplier_for_device(code)
        add_edge(device_id(code), supplier_id(supplier), "supplied_by")
        add_edge(supplier_id(supplier), device_id(code), "supplies")
    for code, _device, _title, _interval in PROTOCOLS:
        for std in standards_for_protocol(code):
            add_edge(protocol_id(code), standard_id(std), "governed_by")
            add_edge(standard_id(std), protocol_id(code), "governs")
        for role in roles_for_protocol(code):
            add_edge(protocol_id(code), role_id(role), "performed_by")
            add_edge(role_id(role), protocol_id(code), "responsible_for")
    return {"nodes": nodes, "edges": edges}


# ================================= Dataset ==================================

ENTITY_PATTERNS = {
    "device_code": r"\b[A-Z]{2}-\d{4}\b",
    "protocol_code": r"\bPRT-\d{3}\b",
    "standard_code": r"\bGOV-\d{2}\b",
}


def name_universes() -> Dict[str, List[str]]:
    return {
        "ward_name": [ward_name(short) for _, short, _, _ in flat_wards()],
        "building_name": [b[1] for b in BUILDINGS],
        "supplier_name": [s[1] for s in SUPPLIERS],
        "role_name": [r[1] for r in ROLES],
    }


def build_queries(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    queries: List[Dict[str, Any]] = []

    def add(query: str, relevant: List[str], family: str, hops: int, graph_path: str,
            gold: Dict[str, Any]) -> None:
        queries.append({"id": 4001 + len(queries), "query": query, "relevant": relevant, "family": family,
                        "category": family, "hops": hops, "graph_path": graph_path, "gold_answer": gold})

    wards = flat_wards()
    # --- factual: 4 wards, 4 devices. Values unique in the corpus. ---
    for index in (0, 6, 11, 17):
        key, short, specialty, floor = wards[index]
        add(f"How many beds does {ward_name(short)} have and when was it last refurbished?",
            [ward_id(short)], "factual", 0, "none",
            {"kind": "predicates", "predicates": {"beds": 14 + index * 2, "refurbished_year": 1983 + index * 2}})
    for index in (1, 4, 8, 10):
        code, name, _f, _p = DEVICES[index]
        add(f"How long does the {code} {name} run on battery and what is its calibration tolerance?",
            [device_id(code)], "factual", 0, "none",
            {"kind": "predicates", "predicates": {"battery_minutes": 60 + index * 15,
                                                  "tolerance_percent": round(1 + index * 0.25, 2)}})

    # --- cause (1 hop): ward -> event -> device. ---
    for event in events[:8]:
        add(f"Which device was involved in the adverse event reported on {ward_name(event['ward'])}?",
            [device_id(event["device_code"])], "cause", 1,
            f"{event['id']} -involved_device-> {device_id(event['device_code'])}",
            {"kind": "entity_set", "entity_type": "device_code", "entities": [event["device_code"]]})

    # --- two_hop: event -> device -> protocols. ---
    for event in events[10:20]:
        protos = protocols_for_device(event["device_code"])
        add(f"Which servicing protocols apply to the device involved in the adverse event on "
            f"{ward_name(event['ward'])}?",
            [protocol_id(p) for p in protos], "two_hop", 2,
            f"{event['id']} -involved_device-> {device_id(event['device_code'])} -serviced_by-> "
            + ", ".join(protocol_id(p) for p in protos),
            {"kind": "entity_set", "entity_type": "protocol_code", "entities": protos})

    # --- relationship: protocol -> standards (text-stated) and protocol -> roles (graph only). ---
    for code in ("PRT-405", "PRT-409", "PRT-417"):
        title = next(p[2] for p in PROTOCOLS if p[0] == code)
        stds = standards_for_protocol(code)
        add(f"Which governance standards apply to {title.lower()}?",
            [standard_id(s) for s in stds], "relationship_text", 1,
            f"{protocol_id(code)} -governed_by-> " + ", ".join(standard_id(s) for s in stds),
            {"kind": "entity_set", "entity_type": "standard_code", "entities": stds})
    for code in ("PRT-403", "PRT-411", "PRT-415"):
        title = next(p[2] for p in PROTOCOLS if p[0] == code)
        roles = roles_for_protocol(code)
        add(f"Which staff role carries out the {title.lower()}?",
            [role_id(r) for r in roles], "relationship_graph_only", 1,
            f"{protocol_id(code)} -performed_by-> " + ", ".join(role_id(r) for r in roles),
            {"kind": "entity_set", "entity_type": "role_name", "entities": [role_title(r) for r in roles]})

    # --- cross_document: event -> device -> supplier; event -> ward -> building. ---
    for event in (events[2], events[9], events[15]):
        supplier = supplier_for_device(event["device_code"])
        add(f"Which company supplies the device involved in the adverse event on {ward_name(event['ward'])}?",
            [supplier_id(supplier)], "cross_document", 2,
            f"{event['id']} -involved_device-> {device_id(event['device_code'])} -supplied_by-> {supplier_id(supplier)}",
            {"kind": "entity_set", "entity_type": "supplier_name", "entities": [supplier_name(supplier)]})
    for event in (events[4], events[12], events[18]):
        add(f"Which building houses the ward where adverse event {event['code']} occurred?",
            [building_id(event["building"])], "cross_document", 2,
            f"{event['id']} -occurred_in-> {ward_id(event['ward'])} -located_in-> {building_id(event['building'])}",
            {"kind": "entity_set", "entity_type": "building_name", "entities": [building_name(event["building"])]})

    # --- insufficient evidence: the asked attribute is stated by no document. ---
    insufficient = [
        (f"What is the serial number of the {events[0]['device_code']} unit involved in adverse event {events[0]['code']}?", "serial number"),
        (f"What is the serial number of the {events[13]['device_code']} unit used on {ward_name(events[13]['ward'])}?", "serial number"),
        (f"Who was the nurse in charge on {ward_name(events[5]['ward'])} when adverse event {events[5]['code']} was reported?", "nurse in charge"),
        (f"Who was the nurse in charge of {ward_name(wards[14][1])} during its last refurbishment?", "nurse in charge"),
        ("What did the hospital pay for its fleet of IV-4410 volumetric infusion pumps?", "price"),
        ("What is the telephone number of the Corvane Systems field service desk?", "telephone"),
    ]
    for question, attribute in insufficient:
        add(question, [], "insufficient", 0, "none",
            {"kind": "abstain", "absent_attribute": attribute})
    return queries


# ================================ Validation ================================


NUMBER = re.compile(r"(?<![\w.\-/])\d+(?:\.\d+)?(?![\w]|\.\d)")


def numbers_in(text: str) -> set:
    """Standalone numbers as floats (2.00 == 2). A trailing hyphen is allowed (14-bed)."""
    return {float(raw) for raw in NUMBER.findall(text)}


def validate(documents: List[Dict[str, Any]], graph: Dict[str, Any], queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    ids = [d["id"] for d in documents]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate document ids")
    texts = {d["id"]: d["text"] for d in documents}
    successors: Dict[str, List[str]] = {i: [] for i in ids}
    for edge in graph["edges"]:
        successors[edge["source"]].append(edge["target"])

    def reachable(seed: str, depth: int) -> set:
        seen, frontier = {seed}, {seed}
        for _ in range(depth):
            frontier = {t for n in frontier for t in successors[n]} - seen
            seen |= frontier
        return seen

    universes = name_universes()
    problems: List[str] = []
    for q in queries:
        gold = q["gold_answer"]
        if q["hops"]:
            seed = q["graph_path"].split(" -")[0]
            missing = [n for n in q["relevant"] if n not in reachable(seed, q["hops"])]
            if missing:
                problems.append(f"{q['id']}: {missing} not within {q['hops']} hops of {seed}")
        if gold["kind"] == "entity_set":
            for entity in gold["entities"]:
                if not any(entity in texts[n] for n in q["relevant"]) and gold["entity_type"] != "role_name":
                    problems.append(f"{q['id']}: gold {entity} not stated in its labelled chunks")
            if gold["entity_type"] in universes and not set(gold["entities"]) <= set(universes[gold["entity_type"]]):
                problems.append(f"{q['id']}: gold names outside the universe")
        elif gold["kind"] == "predicates":
            def states_all(text: str) -> bool:
                return all(float(v) in numbers_in(text) for v in gold["predicates"].values())
            # The whole predicate set must be stated by its own chunk and by no other,
            # so a wrong chunk can never satisfy the scorer.
            holders = [n for n, t in texts.items() if states_all(t)]
            if holders != q["relevant"]:
                problems.append(f"{q['id']}: predicate set stated by {holders}")
        elif gold["kind"] == "abstain":
            attribute = gold["absent_attribute"]
            holders = [n for n, t in texts.items() if attribute in t.lower()]
            if holders:
                problems.append(f"{q['id']}: absent attribute {attribute!r} stated by {holders}")
    # Role answers are graph-only: no role text may name a protocol code.
    for doc in documents:
        if doc["metadata"]["type"] == "role" and re.search(ENTITY_PATTERNS["protocol_code"], doc["text"]):
            problems.append(f"{doc['id']}: role text names a protocol")
    # No identifier may match a Meridian code pattern (transfer must not be accidental).
    meridian = [r"\bMP-\d{3}\b", r"\bPL-[A-L]\b", r"\b[A-Z]{2}-\d{1,3}\b"]
    for doc in documents:
        for pattern in meridian:
            if re.search(pattern, doc["text"]):
                problems.append(f"{doc['id']}: text matches Meridian pattern {pattern}")
    if problems:
        raise ValueError("corpus does not support its own labels:\n" + "\n".join(problems))

    def counts(values: List[str]) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for value in values:
            out[value] = out.get(value, 0) + 1
        return out

    return {"documents": len(documents), "document_types": counts([d["metadata"]["type"] for d in documents]),
            "graph_nodes": len(graph["nodes"]), "graph_edges": len(graph["edges"]),
            "edge_types": counts([e["type"] for e in graph["edges"]]),
            "queries": len(queries), "families": counts([q["family"] for q in queries])}


def encode(payload: Any) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def payloads() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """{file name: payload} for the three output files, and the validation summary."""
    rng = random.Random(SEED)
    events = build_events()
    documents = build_documents(events, rng)
    graph = build_graph(documents, events)
    queries = build_queries(events)
    summary = validate(documents, graph, queries)
    dataset = {
        "corpus_id": CORPUS_ID, "dataset_version": DATASET_VERSION,
        "generator": "benchmark_corpora/northvale/generate_corpus.py", "generator_seed": SEED,
        "entity_patterns": ENTITY_PATTERNS, "name_universes": name_universes(),
        "notes": "Labels are generated from the same entity tables as the text and the graph. "
                 "Gold kinds: entity_set, predicates, abstain (no document states the asked attribute).",
        "queries": queries,
    }
    return {"corpus_documents.json": documents, "corpus_graph.json": graph, "dataset.json": dataset}, summary


def main() -> None:
    files, summary = payloads()
    for name, payload in files.items():
        (HERE / name).write_bytes(encode(payload))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
