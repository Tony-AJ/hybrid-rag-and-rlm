"""Stage 14 step 3: the Gloss frontend and the backend agree on the API.

Every `/v1` call in Frontend/src (method and path) must be a route the backend serves,
so renaming or removing a route breaks CI here rather than a page in production. The
reverse is checked for the product routes the frontend is expected to use.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.routing import APIRoute

from app.main import app

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Frontend" / "src"
LITERAL = re.compile(r"""`((?:\$\{API_BASE\})?/v1/[^`]*)`|['"](/v1/[^'"\s]*)['"]""")
HELPER = re.compile(r"\b(get|post|patch|put|del)\b\s*(?:<|\()")
REQUEST = re.compile(r"""\b(?:request|xhr\.open)\(\s*['"](GET|POST|PATCH|PUT|DELETE)['"]""")
METHODS = {"get": "GET", "post": "POST", "patch": "PATCH", "put": "PUT", "del": "DELETE"}


def normalise(path: str) -> str:
    path = re.sub(r"\$\{[^}]*\?[^}]*\}$", "", path)  # `${withData ? '?delete_data=true' : ''}`
    path = path.replace("${API_BASE}", "").split("?")[0]
    return re.sub(r"\$\{[^}]*\}|\{[^}]*\}", "{}", path)


def frontend_calls():
    calls = set()
    for file in sorted(SRC.rglob("*.ts*")):
        lines = file.read_text(encoding="utf-8").splitlines()
        for number, line in enumerate(lines):
            if line.strip().startswith(("//", "*", "/*")):
                continue
            for match in LITERAL.finditer(line):
                literal = match.group(1) or match.group(2)
                before = "\n".join(lines[max(0, number - 2) : number]) + "\n" + line[: match.start()]
                if "signInRequest" in before.splitlines()[-1] or "path: '" in line:
                    method = "POST"  # signInRequest posts to the login and register routes
                elif re.search(r"\bstream\(\s*$", before) or re.search(r"\bstream\(\s*$", before.rstrip()):
                    method = "POST"
                else:
                    found = [(m.start(), m.group(1)) for m in REQUEST.finditer(before)]
                    found += [(m.start(), METHODS[m.group(1)]) for m in HELPER.finditer(before)]
                    found += [(m.start(), "GET") for m in re.finditer(r"\bfetch\(", before)]
                    if not found:
                        raise AssertionError(f"cannot tell the method of {literal} in {file.name}:{number + 1}")
                    method = max(found)[1]
                calls.add((method, normalise(literal), f"{file.relative_to(SRC)}:{number + 1}"))
    return calls


def backend_routes():
    routes = set()
    for route in app.routes:
        if isinstance(route, APIRoute):
            for method in route.methods - {"HEAD", "OPTIONS"}:
                routes.add((method, normalise(route.path)))
    return routes


def test_the_scan_finds_the_frontend_calls():
    calls = {(m, p) for m, p, _ in frontend_calls()}
    # spot checks that the scanner reads every call form the client uses
    assert ("POST", "/v1/kb/{}/ask") in calls  # stream(), path on the next line
    assert ("POST", "/v1/documents") in calls  # xhr.open
    assert ("POST", "/v1/auth/login") in calls  # signInRequest
    assert ("GET", "/v1/auth/options") in calls  # fetch
    assert ("DELETE", "/v1/admin/users/{}") in calls  # del with a conditional query
    assert ("POST", "/v1/documents/{}/reingest") in calls  # request('POST', ...)
    assert ("GET", "/v1/knowledge-bases") in calls  # get<Page<...>>(...)
    assert len(calls) >= 40


@pytest.mark.parametrize("method, path, where", sorted(frontend_calls()))
def test_every_frontend_call_is_served(method, path, where):
    assert (method, path) in backend_routes(), f"{where}: {method} {path} is not a backend route"


def test_the_main_product_routes_are_used_by_the_frontend():
    used = {(m, p) for m, p, _ in frontend_calls()}
    expected = {
        ("GET", "/v1/me"), ("GET", "/v1/knowledge-bases"), ("POST", "/v1/knowledge-bases"),
        ("GET", "/v1/knowledge-bases/{}/documents"), ("POST", "/v1/documents"), ("DELETE", "/v1/documents/{}"),
        ("POST", "/v1/retrieval/search"), ("POST", "/v1/kb/{}/ask"), ("GET", "/v1/conversations/{}"),
        ("GET", "/v1/history"), ("POST", "/v1/messages/{}/feedback"), ("GET", "/v1/admin/audit"),
    }  # fmt: skip
    assert expected <= used, expected - used
