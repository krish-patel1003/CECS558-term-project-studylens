"""E-G (part 2): load test of the StudyLens API, and a simulation of the GPU queue.

A. Real load test of the CPU tier (everything that needs no GPU). The API is started here (uvicorn, one worker,
   EXTRACTOR_BACKEND=annotation) and driven by N concurrent virtual students. One session =
     GET  /api/samples                    list the diagrams
     POST /api/extract                    upload a figure; the annotation backend hashes it and returns the stored
                                          graph, which is the production CACHE-HIT path (a classmate already
                                          uploaded the same figure)
     POST /api/ask_exact  x 3             three questions answered by the deterministic graph query
   Reported per concurrency level: sessions and requests per second, p50 / p95 / max latency, errors.

B. Simulated GPU tier (cannot be load-tested here: no GPU). A discrete-event simulation of one FIFO queue per
   T4 serving Qwen2.5-VL-3B one request at a time, with service times drawn from the MEASURED T4 distributions
   (results/latency.json: scene graph v2d, explanation). Each active student uploads diagrams at the peak-hour
   rate of the cost model (30 diagrams a month, 15% of a day's load in the busiest hour, 20% cache hits) and
   asks for 5 explanations per diagram. Reported: p50 / p95 time from upload to graph, per number of students
   and GPUs. It is a model, labelled as such.

    python scripts/load_test.py                 # writes results/load_test.json
"""

from __future__ import annotations

import asyncio
import heapq
import json
import os
import random
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 8765
BASE = f"http://127.0.0.1:{PORT}"
QUESTIONS = ["What points to B?", "Is there an arrow from A to B?", "What is downstream of A?"]


def pct(v, q):
    v = sorted(v)
    return round(v[min(len(v) - 1, int(q * len(v)))], 4) if v else None


async def session(client, sample: tuple[str, bytes, list[str]], lat: list, errors: list):
    name, data, qs = sample

    async def timed(coro):
        t = time.perf_counter()
        try:
            r = await coro
            if r.status_code >= 400:
                errors.append(r.status_code)
        except Exception as exc:  # noqa: BLE001
            errors.append(type(exc).__name__)
            r = None
        lat.append(time.perf_counter() - t)
        return r

    await timed(client.get(f"{BASE}/api/samples"))
    r = await timed(client.post(f"{BASE}/api/extract", files={"file": (name, data, "image/png")}))
    if r is None or r.status_code != 200:
        return
    g = r.json()
    for q in qs[:3]:
        await timed(client.post(f"{BASE}/api/ask_exact", json={"graph": g, "question": q}))


async def run_level(users: int, seconds: float, samples) -> dict:
    import httpx

    lat, errors, done = [], [], [0]
    limits = httpx.Limits(max_connections=users, max_keepalive_connections=users)
    async with httpx.AsyncClient(timeout=60, limits=limits) as client:
        stop = time.perf_counter() + seconds
        rng = random.Random(users)

        async def user():
            while time.perf_counter() < stop:
                await session(client, rng.choice(samples), lat, errors)
                done[0] += 1

        t0 = time.perf_counter()
        await asyncio.gather(*(user() for _ in range(users)))
        wall = time.perf_counter() - t0
    return {"virtual_users": users, "seconds": round(wall, 1), "sessions": done[0], "requests": len(lat),
            "sessions_per_s": round(done[0] / wall, 1), "requests_per_s": round(len(lat) / wall, 1),
            "latency_p50_ms": round(1000 * pct(lat, 0.5), 1), "latency_p95_ms": round(1000 * pct(lat, 0.95), 1),
            "latency_max_ms": round(1000 * max(lat), 1), "errors": len(errors)}


def cpu_tier(levels=(1, 8, 32, 128), seconds=20.0) -> dict:
    man = json.loads((ROOT / "data" / "synthetic" / "manifest.json").read_text())
    samples = [(d["file"], (ROOT / "data" / "synthetic" / d["file"]).read_bytes(),
                [q["question"] for q in d["questions"]]) for d in man["diagrams"]]
    env = dict(os.environ, EXTRACTOR_BACKEND="annotation", PYTHONUNBUFFERED="1")
    log = open(ROOT / "external" / "load_test_server.log", "w")
    srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "studylens.app:app", "--port", str(PORT), "--log-level", "warning"],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        import httpx

        for _ in range(120):
            try:
                if httpx.get(f"{BASE}/api/health", timeout=2).status_code == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(0.5)
        else:
            raise SystemExit("server did not start; see external/load_test_server.log")
        asyncio.run(run_level(4, 3, samples))  # warm-up
        out = []
        for u in levels:
            r = asyncio.run(run_level(u, seconds, samples))
            print(f"  {u:4d} users: {r['requests_per_s']:7.1f} req/s, p50 {r['latency_p50_ms']} ms, p95 {r['latency_p95_ms']} ms, "
                  f"errors {r['errors']}", flush=True)
            out.append(r)
    finally:
        srv.terminate()
        srv.wait(10)
    return {"server": "uvicorn, 1 worker process, EXTRACTOR_BACKEND=annotation, this machine",
            "session": "GET /api/samples, POST /api/extract (cache hit), 3 x POST /api/ask_exact", "levels": out}


def gpu_tier(seed=0) -> dict:
    lat = json.loads((ROOT / "results" / "latency.json").read_text())
    cache = ROOT / "external" / "grounding_runs" / "grounding_cache.jsonl"
    ext, expl = [], []
    for line in cache.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r["key"].startswith("dsg_v2d|") and r.get("latency_s"):
            ext.append(r["latency_s"])
        elif r["key"].startswith("ours_v2d_x3|") and r.get("total_s"):
            expl.append(r["total_s"])
    if not (ext and expl):
        raise SystemExit('no T4 timings in the grounding cache')
    diagrams_month, peak_share, cache_hit, explains = 30, 0.15, 0.2, 5
    per_student_peak_h = diagrams_month / 30 * peak_share  # diagrams per active student in the busiest hour

    def simulate(students: int, gpus: int, hours: float = 20.0):
        rng = random.Random(seed + students * 7 + gpus)
        lam = students * per_student_peak_h / 3600  # diagram uploads per second
        events, t = [], 0.0
        while t < hours * 3600:  # Poisson uploads; explanations follow at 30-90 s intervals
            t += rng.expovariate(lam)
            if rng.random() >= cache_hit:
                events.append((t, "extract", rng.choice(ext)))
            tq = t + rng.choice(ext)
            for _ in range(explains):
                tq += rng.uniform(30, 90)
                events.append((tq, "explain", rng.choice(expl)))
        events.sort()
        free = [0.0] * gpus  # min-heap of the times each GPU becomes free (FIFO dispatch)
        heapq.heapify(free)
        resp = {"extract": [], "explain": []}
        busy = 0.0
        for arr, kind, s in events:
            g = heapq.heappop(free)
            start = max(arr, g)
            heapq.heappush(free, start + s)
            busy += s
            resp[kind].append(start + s - arr)
        # drop the first 10% of each kind (the queue starts empty)
        ex = resp["extract"][len(resp["extract"]) // 10:]
        ep = resp["explain"][len(resp["explain"]) // 10:]
        return {"students_active_in_peak_hour": students, "gpus": gpus,
                "utilisation": round(busy / (gpus * (events[-1][0] if events else 1)), 2),
                "upload_to_graph_p50_s": round(st.median(ex), 1), "upload_to_graph_p95_s": round(pct(ex, 0.95), 1),
                "explanation_p95_s": round(pct(ep, 0.95), 1)}

    rows = [simulate(n, g) for g, ns in ((1, (25, 50, 100, 150, 200)), (2, (200, 300, 400)), (4, (400, 600, 800)))
            for n in ns]
    return {"model": "discrete-event simulation, FIFO, one request per GPU at a time (no batching)",
            "service_times": {"scene_graph_s (measured T4, v2d)": lat["t4"]["stages"]
                              ["scene_graph_final (v2d: OCR + grouping + detector + Qwen grounding)"],
                              "explanation_s (measured T4)": lat["t4"]["stages"]["explanation (walk-through with part references)"]},
            "load": {"diagrams_per_active_student_month": diagrams_month, "peak_hour_share_of_daily_load": peak_share,
                     "cache_hit_rate": cache_hit, "explanations_per_diagram": explains,
                     "diagram_uploads_per_student_in_peak_hour": per_student_peak_h},
            "rows": rows}


def main() -> int:
    out = {"title": "E-G: load test (CPU tier, measured) and GPU queue (simulated from measured T4 times)"}
    print("A. CPU tier (real requests)")
    out["cpu_tier_measured"] = cpu_tier()
    print("B. GPU tier (simulated)")
    out["gpu_tier_simulated"] = gpu_tier()
    for r in out["gpu_tier_simulated"]["rows"]:
        print(" ", r)
    (ROOT / "results" / "load_test.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
