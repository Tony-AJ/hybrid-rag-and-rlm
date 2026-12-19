"""Load test and restart recovery against a real server process (Stage 15 step 4).

    python scripts/load_test.py [--users 1,4,8,16,32] [--seconds 20] [--model-ms 1500]

Starts the API (uvicorn, one process, as deployed) on a free port with temporary data,
auth on, rate limits off and the mock model waiting --model-ms per call, so a question
costs what it costs with a hosted model without spending tokens. Then:

1. ingests the Ashmere Water corpus;
2. for each user count, every user asks the Ashmere questions back to back for --seconds
   (POST /v1/answers), each with a unique suffix so no cache helps: throughput,
   latency p50/p95/p99, errors, server CPU and memory;
3. a mixed phase: 8 users asking while 2 users upload new documents;
4. queues 6 uploads and kills the server hard (no shutdown), starts it again on the same
   data, and checks: ready, the queued documents are ingested, counts and answers intact.

Results go to eval/results/load_test.json.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import secrets
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "eval" / "product" / "corpus"
QUESTIONS = [q["question"] for q in json.loads((ROOT / "eval/product/questions.json").read_text("utf-8"))["questions"]]
MEDIA = {".md": "text/markdown", ".pdf": "application/pdf", ".docx": "application/octet-stream"}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def pct(values, q):
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 1) if ordered else None


class Server:
    def __init__(self, data: Path, port: int, model_ms: int, key: str):
        self.data, self.port, self.url = data, port, f"http://127.0.0.1:{port}"
        self.env = {
            **os.environ,
            "APP_ENV": "dev",
            "AUTH_ENABLED": "true",
            "ADMIN_API_KEY": key,
            "LLM_PROVIDER": "mock",
            "LLM_MOCK_LATENCY_MS": str(model_ms),
            "DATABASE_URL": f"sqlite:///{(data / 'app.sqlite3').as_posix()}",
            "KB_STORE_DIR": str(data / "kb_chroma"),
            "UPLOAD_DIR": str(data / "uploads"),
            "VECTOR_DB_PATH": str(data / "research_chroma"),
            "GRAPH_DB_PATH": str(data / "research_graph.json"),
            "INGESTION_WORKER_ENABLED": "true",
            "ENABLE_RESEARCH_ROUTES": "false",
            "RATE_LIMIT_PER_MIN": "0",
            "RATE_LIMIT_MODEL_PER_MIN": "0",
            "LOG_LEVEL": "WARNING",
        }
        self.proc = None

    def start(self) -> float:
        t = time.perf_counter()
        log = open(self.data / f"server-{int(time.time())}.log", "w")  # noqa: SIM115  (the server writes to it)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.main:app", "--port", str(self.port)],
            cwd=ROOT,
            env=self.env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                if httpx.get(f"{self.url}/ready", timeout=2).status_code == 200:
                    return round(time.perf_counter() - t, 1)
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise SystemExit("the server did not become ready")

    def kill(self) -> None:
        psutil.Process(self.proc.pid).kill()  # no graceful shutdown: the recovery case
        self.proc.wait(10)

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(10)


def upload(client: httpx.Client, kb_id: str, name: str, data: bytes) -> dict:
    res = client.post("/v1/documents", data={"kb_id": kb_id}, files={"file": (name, data, MEDIA[Path(name).suffix])})
    res.raise_for_status()
    return res.json()["document"]


def wait_ingested(client: httpx.Client, kb_id: str, expected: int, timeout: float = 300) -> float:
    t = time.perf_counter()
    while time.perf_counter() - t < timeout:
        docs = client.get(f"/v1/knowledge-bases/{kb_id}/documents", params={"limit": 500}).json()["documents"]
        done = [d for d in docs if d["status"] in ("completed", "failed")]
        if len(docs) >= expected and len(done) == len(docs):
            return round(time.perf_counter() - t, 1)
        time.sleep(0.5)
    raise SystemExit(f"ingestion did not finish in {timeout}s")


class Sampler(threading.Thread):
    """Server CPU and memory every 0.5 s."""

    def __init__(self, pid: int):
        super().__init__(daemon=True)
        self.proc, self.stop_event, self.cpu, self.rss = psutil.Process(pid), threading.Event(), [], []

    def run(self):
        procs = [self.proc] + self.proc.children(recursive=True)
        for p in procs:
            p.cpu_percent(None)
        while not self.stop_event.wait(0.5):
            try:
                self.cpu.append(sum(p.cpu_percent(None) for p in procs))
                self.rss.append(sum(p.memory_info().rss for p in procs) / 2**20)
            except psutil.Error:
                pass

    def result(self):
        self.stop_event.set()
        self.join(2)
        return {
            "cpu_percent_mean": round(statistics.fmean(self.cpu), 1) if self.cpu else None,
            "cpu_percent_max": round(max(self.cpu), 1) if self.cpu else None,
            "rss_mb_max": round(max(self.rss), 1) if self.rss else None,
        }


def phase(server: Server, key: str, kb_id: str, askers: int, seconds: float, uploaders: int = 0) -> dict:
    latencies, errors, uploads = [], [], []
    stop = time.perf_counter() + seconds
    lock = threading.Lock()

    def ask_loop(i: int):
        rnd = random.Random(i)
        with httpx.Client(base_url=server.url, headers={"Authorization": f"Bearer {key}"}, timeout=120) as c:
            while time.perf_counter() < stop:
                t = time.perf_counter()
                try:
                    # a unique suffix so every question is new: the query-vector cache never helps (worst case)
                    question = f"{rnd.choice(QUESTIONS)} (ref {i}-{rnd.getrandbits(32):08x})"
                    res = c.post("/v1/answers", json={"question": question, "kb_id": kb_id})
                    ok = res.status_code == 200
                except httpx.HTTPError as exc:
                    ok, res = False, exc
                with lock:
                    if ok:
                        latencies.append((time.perf_counter() - t) * 1000)
                    else:
                        errors.append(str(getattr(res, "status_code", res))[:80])

    def upload_loop(i: int):
        n = 0
        with httpx.Client(base_url=server.url, headers={"Authorization": f"Bearer {key}"}, timeout=120) as c:
            while time.perf_counter() < stop:
                text = f"# Field note {i}-{n}\n\nDepot {i}-{n} has {n + 3} service bays and opens at 07:00.\n" * 20
                try:
                    upload(c, kb_id, f"note-{i}-{n}-{secrets.token_hex(3)}.md", text.encode())
                    uploads.append(1)
                except httpx.HTTPError as exc:
                    errors.append(f"upload {exc}"[:80])
                n += 1
                time.sleep(0.5)

    sampler = Sampler(server.proc.pid)
    sampler.start()
    threads = [threading.Thread(target=ask_loop, args=(i,)) for i in range(askers)]
    threads += [threading.Thread(target=upload_loop, args=(i,)) for i in range(uploaders)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    return {
        "users": askers,
        "uploaders": uploaders,
        "seconds": round(wall, 1),
        "answers": len(latencies),
        "answers_per_second": round(len(latencies) / wall, 2),
        "latency_ms": {"p50": pct(latencies, 0.5), "p95": pct(latencies, 0.95), "p99": pct(latencies, 0.99)},
        "errors": len(errors),
        "error_samples": sorted(set(errors))[:5],
        "uploads": len(uploads),
        **sampler.result(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--users", default="1,4,8,16,32")
    parser.add_argument("--seconds", type=float, default=20)
    parser.add_argument("--model-ms", type=int, default=1500, help="simulated model time per call")
    parser.add_argument("--out", type=Path, default=ROOT / "eval" / "results" / "load_test.json")
    args = parser.parse_args()
    data = Path(tempfile.mkdtemp(prefix="load-test-"))
    key = "hrr_" + secrets.token_urlsafe(24)
    server = Server(data, free_port(), args.model_ms, key)
    out = {
        "machine": {"logical_cpus": psutil.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1)},
        "model_ms_per_call": args.model_ms,
        "phases": [],
    }
    try:
        out["startup_seconds"] = server.start()
        client = httpx.Client(base_url=server.url, headers={"Authorization": f"Bearer {key}"}, timeout=120)
        kb_id = client.post("/v1/knowledge-bases", json={"name": "ashmere"}).json()["id"]
        files = sorted(CORPUS.iterdir())
        for path in files:
            upload(client, kb_id, path.name, path.read_bytes())
        out["corpus_ingest_seconds"] = wait_ingested(client, kb_id, len(files))
        out["rss_mb_idle"] = round(psutil.Process(server.proc.pid).memory_info().rss / 2**20, 1)

        for users in [int(x) for x in args.users.split(",")]:
            row = phase(server, key, kb_id, users, args.seconds)
            out["phases"].append(row)
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "users",
                            "answers_per_second",
                            "latency_ms",
                            "errors",
                            "cpu_percent_mean",
                            "rss_mb_max",
                        )
                    }
                )
            )
        mixed = phase(server, key, kb_id, 8, args.seconds, uploaders=2)
        out["mixed"] = mixed
        print(
            json.dumps(
                {k: mixed[k] for k in ("users", "uploaders", "uploads", "answers_per_second", "latency_ms", "errors")}
            )
        )

        # restart recovery: queue uploads, kill without shutdown, start again on the same data
        before = client.get(f"/v1/knowledge-bases/{kb_id}").json()
        queued = [
            upload(client, kb_id, f"queued-{i}.md", f"# Queued {i}\n\nPump Q-{i} serves Yard {i}.\n".encode())["id"]
            for i in range(6)
        ]
        server.kill()
        client.close()
        out["restart_seconds"] = server.start()
        client = httpx.Client(base_url=server.url, headers={"Authorization": f"Bearer {key}"}, timeout=120)
        docs_total = before["stats"]["documents"] + len(queued) if "stats" in before else None
        out["recovery_ingest_seconds"] = wait_ingested(client, kb_id, docs_total or 0)
        states = {d: client.get(f"/v1/documents/{d}").json()["status"] for d in queued}
        after = client.get(f"/v1/knowledge-bases/{kb_id}").json()
        answer = client.post("/v1/answers", json={"question": "What is the capacity of pump P-310?", "kb_id": kb_id})
        hits = client.post("/v1/retrieval/search", json={"kb_id": kb_id, "query": "Pump Q-3 serves which yard"}).json()
        out["recovery"] = {
            "queued_documents": len(queued),
            "queued_completed": sum(s == "completed" for s in states.values()),
            "documents_before": before.get("stats", {}).get("documents"),
            "documents_after": after.get("stats", {}).get("documents"),
            "answer_status_after_restart": answer.status_code,
            "queued_text_searchable": any("Q-3" in e["text"] for e in hits.get("evidence", [])),
        }
        print(json.dumps(out["recovery"]))
    finally:
        server.stop()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"results: {args.out}")
    shutil.rmtree(data, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
