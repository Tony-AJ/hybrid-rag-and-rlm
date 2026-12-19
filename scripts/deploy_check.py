"""Smoke check of a deployed stack, through the same URL users reach (Stage 16).

    python scripts/deploy_check.py --url https://gloss.example.org            # key from DEPLOY_CHECK_KEY
    python scripts/deploy_check.py --url http://localhost:3000 --expect-provider-failure

Run it after every staging and production deploy, and after a rollback. It checks, in order:

  frontend   the app shell and its health endpoint are served, with security headers
  health     /api/health and /api/ready (every readiness check passes)
  auth       the API refuses a request without a key (401)
  upload     a small document goes into a new knowledge base and is ingested
  ask        a question about it is answered, with a citation to that document
             (with --expect-provider-failure: the answer fails cleanly with 503 and
             search still works without the model)
  delete     the document is deleted and no longer found by search
  cleanup    the knowledge base is deleted

The key needs the right to create knowledge bases: an admin key, or an editor's own key.
It is read from --key or the DEPLOY_CHECK_KEY environment variable and never printed.
Prints one JSON line per check; exits 1 when any check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import time
from typing import Any, Callable, Dict, List

import httpx

FACT = "Depot {tag} opens at 06:15 and has 14 service bays."
QUESTION = "When does Depot {tag} open?"


class Check:
    def __init__(self) -> None:
        self.results: List[Dict[str, Any]] = []

    def run(self, name: str, fn: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        try:
            detail = fn()
            ok = True
        except Exception as exc:  # noqa: BLE001 - every failure is reported, not raised
            detail, ok = f"{type(exc).__name__}: {exc}"[:300], False
        row = {"check": name, "ok": ok, "ms": round((time.perf_counter() - started) * 1000)}
        if detail is not None:
            row["detail"] = detail
        self.results.append(row)
        print(json.dumps(row), flush=True)
        return detail if ok else None

    @property
    def ok(self) -> bool:
        return all(r["ok"] for r in self.results)


def expect(cond: bool, message: str) -> None:
    if not cond:
        raise AssertionError(message)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", default="http://localhost:3000", help="public base URL of the frontend")
    parser.add_argument("--api-prefix", default="/api", help="where the frontend proxies the API")
    parser.add_argument("--key", default=os.environ.get("DEPLOY_CHECK_KEY", ""))
    parser.add_argument(
        "--expect-provider-failure", action="store_true", help="the model is down on purpose: answers must 503"
    )
    parser.add_argument("--timeout", type=float, default=180, help="seconds to wait for ingestion and answers")
    args = parser.parse_args(argv)
    if not args.key:
        parser.error("no key: pass --key or set DEPLOY_CHECK_KEY")

    base = args.url.rstrip("/")
    api = base + args.api_prefix
    tag = secrets.token_hex(3).upper()
    check = Check()
    state: Dict[str, Any] = {}
    client = httpx.Client(timeout=args.timeout, follow_redirects=True)
    h = {"Authorization": f"Bearer {args.key}"}

    def frontend():
        page = client.get(base + "/")
        expect(page.status_code == 200 and '<div id="root">' in page.text, f"app shell: {page.status_code}")
        for header in ("x-content-type-options", "x-frame-options", "content-security-policy"):
            expect(header in page.headers, f"missing header {header}")
        expect(client.get(base + "/healthz").status_code == 200, "frontend /healthz")
        return {"server": page.headers.get("server", "")}

    def health():
        expect(client.get(api + "/health").status_code == 200, "/health")
        ready = client.get(api + "/ready")
        body = ready.json()
        failing = [k for k, v in body.get("checks", {}).items() if not v.get("ok")]
        expect(ready.status_code == 200, f"/ready {ready.status_code}, failing: {failing}")
        return {"env": body.get("env"), "schema_version": body["checks"]["metadata_db"].get("schema_version")}

    def auth():
        res = client.get(api + "/v1/knowledge-bases")
        expect(res.status_code == 401, f"no key gave {res.status_code}, expected 401")
        me = client.get(api + "/v1/me", headers=h)
        expect(me.status_code == 200, f"key refused: {me.status_code}")
        return {"role": me.json().get("role")}

    def upload():
        kb = client.post(api + "/v1/knowledge-bases", json={"name": f"deploy-check-{tag}"}, headers=h)
        expect(kb.status_code in (200, 201), f"create knowledge base: {kb.status_code} {kb.text[:200]}")
        state["kb"] = kb.json()["id"]
        text = f"# Depot {tag}\n\n{FACT.format(tag=tag)}\n"
        res = client.post(
            api + "/v1/documents",
            data={"kb_id": state["kb"]},
            files={"file": (f"depot-{tag}.md", text.encode(), "text/markdown")},
            headers=h,
        )
        expect(res.status_code == 202, f"upload: {res.status_code} {res.text[:200]}")
        doc = res.json()["document"]
        state["doc"] = doc["id"]
        deadline = time.time() + args.timeout
        while time.time() < deadline:
            status = client.get(f"{api}/v1/documents/{doc['id']}", headers=h).json()["status"]
            if status in ("completed", "failed"):
                break
            time.sleep(0.5)
        expect(status == "completed", f"ingestion ended {status}")
        return {"document": doc["id"]}

    def search(query: str) -> List[Dict[str, Any]]:
        res = client.post(api + "/v1/retrieval/search", json={"kb_id": state["kb"], "query": query}, headers=h)
        expect(res.status_code == 200, f"search: {res.status_code}")
        return res.json()["evidence"]

    def ask():
        res = client.post(
            api + "/v1/answers", json={"question": QUESTION.format(tag=tag), "kb_id": state["kb"]}, headers=h
        )
        if args.expect_provider_failure:
            expect(res.status_code == 503, f"expected 503 from a failing provider, got {res.status_code}")
            found = {e["source"]["document_id"] for e in search(f"Depot {tag} opening")}
            expect(state["doc"] in found, "search without the model did not find the document")
            return {"answer_status": 503, "search_without_model": True}
        expect(res.status_code == 200, f"answer: {res.status_code} {res.text[:200]}")
        body = res.json()
        cited = {c["document_id"] for c in body.get("citations", [])}
        expect(body.get("status") == "answered", f"answer status {body.get('status')}")
        expect(state["doc"] in cited, "the answer does not cite the uploaded document")
        return {"status": body["status"], "citations": len(body["citations"]), "usage": body.get("usage")}

    def delete():
        res = client.delete(f"{api}/v1/documents/{state['doc']}", headers=h)
        expect(res.status_code == 200, f"delete: {res.status_code}")
        expect(client.get(f"{api}/v1/documents/{state['doc']}", headers=h).status_code == 404, "still readable")
        found = {e["source"]["document_id"] for e in search(f"Depot {tag} opening")}
        expect(state["doc"] not in found, "deleted document still found by search")
        return {"removed": res.json().get("chunks_removed")}

    def cleanup():
        res = client.delete(f"{api}/v1/knowledge-bases/{state['kb']}", headers=h)
        expect(res.status_code in (200, 204), f"delete knowledge base: {res.status_code}")

    check.run("frontend", frontend)
    check.run("health", health)
    if check.run("auth", auth) is not None:
        if check.run("upload", upload) is not None:
            check.run("ask", ask)
            check.run("delete", delete)
        if "kb" in state:
            check.run("cleanup", cleanup)
    print(json.dumps({"ok": check.ok, "passed": sum(r["ok"] for r in check.results), "checks": len(check.results)}))
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
