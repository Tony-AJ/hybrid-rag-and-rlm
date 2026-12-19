"""Build the Ashmere Water product evaluation corpus (Stage 14 step 4).

    python eval/product/build_corpus.py          # writes eval/product/corpus/ and corpus_manifest.json

Ashmere Water is a fictional regional water utility: a domain unlike the Meridian
(transit) and Northvale (hospital) research corpora. The ten documents are written the
way such documents are written, in three formats (Markdown, PDF, DOCX), with tables,
numbered sections, a contract, an incident report, a survey that disagrees with the
asset register, and a revised standard that replaces an earlier one. They were not
phrased for the rule extractor or the retriever.

`versions/` holds documents uploaded during the run as new versions (the evaluation
asks again after the replacement). The manifest records the SHA-256 of each committed
file and `product_eval.py` refuses a corpus that does not match it. (DOCX archives carry
a timestamp, so rebuilding changes their hashes: rebuild only to change the corpus, and
then bump CORPUS_VERSION.)
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from tests.doc_fixtures import make_docx, make_pdf  # noqa: E402  (pure byte builders, no test code)

CORPUS_VERSION = "ashmere-water-v1"

MARKDOWN = {
    "asset-register-2026.md": """# Ashmere Water asset register 2026

Maintained by the Asset Management team. Figures are nameplate values unless stated.

## Pumping and booster stations

| Station | District | Pump | Model | Capacity (L/s) | Commissioned |
|---|---|---|---|---|---|
| Fenwick Pumping Station | North District | P-220 | HX-90 | 180 | 2011 |
| Corley Pumping Station | North District | P-221 | HX-90 | 175 | 2014 |
| Marsh End Pumping Station | South District | P-310 | VT-45 | 95 | 2019 |
| Quarry Lane Pumping Station | South District | P-312 | VT-45 | 90 | 2021 |
| Oldbridge Booster Station | East District | P-405 | HX-60 | 60 | 2008 |

## Notes

The HX-90 units are the largest pumps in the network. Oldbridge Booster Station is
scheduled for replacement in 2027; until then it runs on its original HX-60 pump.
""",
    "incident-report-IR-2026-014.md": """# Incident report IR-2026-014

**Date:** 14 March 2026
**Location:** Fenwick Pumping Station
**Severity:** Major

## Summary

Pump P-220 tripped on high bearing temperature at 03:40. Supply to 2,300 properties
was reduced for 5 hours while the standby arrangement was brought in.

## Cause

The investigation found a failed bearing lubrication line on P-220.

## Response

The control room called the pump supplier at 03:55. Corrin Pumpworks Ltd attended on
site within 3 hours and replaced the lubrication line.

## Follow-up actions

1. The WP-12 interval for P-220 is reduced to 3 months pending an engineering review.
2. Lubrication lines on all HX-90 pumps are to be inspected by 30 June 2026.
""",
    "water-quality-standard-WQ-2.md": """# Water quality standard WQ-2

## 1. Disinfection

Free chlorine at the point of supply must be between 0.2 and 0.5 mg/l.

## 2. Sampling

Samples are taken weekly at every station, and daily at stations that serve more
than 10,000 properties.

## 3. Reporting

A result outside the permitted range is reported to the Water Quality Manager within
1 hour. The Water Quality Manager is Hannah Price.
""",
    "capital-budget-2026.md": """# Capital budget 2026

Approved by the Board in January 2026.

| District | Capital budget (GBP) |
|---|---|
| North District | 1,200,000 |
| South District | 850,000 |
| East District | 400,000 |

The replacement of Oldbridge Booster Station is funded from the East District budget.
Budgets cannot be moved between districts without Board approval.
""",
}

PDFS = {
    "maintenance-standard-MS-4.pdf": (
        "Maintenance Standard MS-4",
        [
            [
                "MAINTENANCE STANDARD MS-4",
                "",
                "1. Scope",
                "This standard applies to every pumping and booster station operated by Ashmere Water.",
                "",
                "2. Work procedures",
                "Work procedure WP-12 applies to the HX-90 pump. It is carried out every 6 months",
                "and requires two technicians.",
                "Work procedure WP-15 applies to the VT-45 pump. It is carried out every 12 months.",
                "Work procedure WP-18 applies to the HX-60 pump. It is carried out every 3 months",
                "because of the age of the units.",
            ],
            [
                "3. Records",
                "Completed procedures are logged in the Hydra maintenance system within 2 working days.",
                "",
                "4. Authority",
                "Procedures on HX-90 pumps must be signed off by the North District lead.",
            ],
        ],
    ),
    "supplier-contract-SC-31.pdf": (
        "Supplier contract SC-31",
        [
            [
                "SUPPLIER CONTRACT SC-31",
                "",
                "1. Parties",
                "Contract SC-31 is between Ashmere Water and Corrin Pumpworks Ltd.",
                "",
                "2. Term",
                "The contract runs from 1 April 2025 to 31 March 2028.",
                "",
                "3. Service levels",
                "The emergency response time is 4 hours from the call.",
                "A penalty of 500 GBP applies for each full hour beyond the response time.",
                "",
                "4. Covered equipment",
                "The contract covers HX-90 and VT-45 pumps. HX-60 pumps are not covered by this contract.",
            ]
        ],
    ),
    "emergency-plan-EP-1.pdf": (
        "Emergency plan EP-1",
        [
            [
                "EMERGENCY PLAN EP-1",
                "",
                "1. Escalation levels",
                "Level 1 applies when a single station is affected; the district lead is informed.",
                "Level 2 applies when more than 1,000 properties lose supply; the Operations Director,",
                "Samuel Brooks, is informed.",
                "Level 3 applies when more than 10,000 properties lose supply; the regulator is informed",
                "within 2 hours.",
            ]
        ],
    ),
}

DOCX = {
    "staff-directory.docx": (
        "Staff directory",
        [
            ("h1", "Staff directory"),
            ("h2", "District leads"),
            ("p", "Dana Okafor leads the North District."),
            ("p", "Ravi Menon leads the South District."),
            ("p", "Elif Kaya leads the East District."),
            ("h2", "Out of hours"),
            ("p", "The on-call engineer for weekends is reached on extension 5120."),
            ("p", "The control room is staffed 24 hours a day."),
        ],
    ),
    "engineering-survey-2026.docx": (
        "Engineering survey 2026",
        [
            ("h1", "Engineering survey 2026"),
            ("p", "Flow tests were carried out in February 2026 on the North and South District pumps."),
            ("h2", "Findings"),
            ("p", "The survey measured pump P-220 at a capacity of 165 L/s."),
            ("p", "The survey measured pump P-312 at a capacity of 90 L/s, matching the asset register."),
            ("h2", "Recommendation"),
            ("p", "The survey recommends that P-220 is re-rated after its bearing repairs."),
        ],
    ),
}

VERSIONS = {
    # uploaded during the run with replaces=<WQ-2 document id>
    "water-quality-standard-WQ-2.md": """# Water quality standard WQ-2 (revision 2)

## 1. Disinfection

Free chlorine at the point of supply must be between 0.2 and 0.5 mg/l.

## 2. Sampling

Samples are taken twice a week at every station, and daily at stations that serve more
than 10,000 properties.

## 3. Reporting

A result outside the permitted range is reported to the Water Quality Manager within
30 minutes. The Water Quality Manager is Hannah Price.
""",
}


def build() -> dict:
    corpus, versions = HERE / "corpus", HERE / "versions"
    corpus.mkdir(exist_ok=True)
    versions.mkdir(exist_ok=True)
    files = {}
    for name, text in MARKDOWN.items():
        files[f"corpus/{name}"] = text.encode("utf-8")
    for name, (title, pages) in PDFS.items():
        files[f"corpus/{name}"] = make_pdf(pages, title=title)
    for name, (title, items) in DOCX.items():
        files[f"corpus/{name}"] = make_docx(items, title=title)
    for name, text in VERSIONS.items():
        files[f"versions/{name}"] = text.encode("utf-8")
    manifest = {"corpus_version": CORPUS_VERSION, "files": {}}
    for rel, data in sorted(files.items()):
        (HERE / rel).write_bytes(data)
        manifest["files"][rel] = hashlib.sha256(data).hexdigest()
    (HERE / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    out = build()
    print(f"{out['corpus_version']}: {len(out['files'])} files")
