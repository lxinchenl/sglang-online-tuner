"""Build independent pressure traces without changing the original workload phases."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics

def read_source(folder):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    trace = folder / "stream.jsonl"
    fingerprint = hashlib.sha256(trace.read_bytes()).hexdigest()
    if fingerprint != (manifest.get("sha256") or manifest["trace_sha256"]):
        raise ValueError(f"Original trace checksum mismatch: {trace}")
    if "segments" in manifest:
        phases = [(p["seg_id"], p["start_s"], p["end_s"]) for p in manifest["segments"]]
    else:
        phases = [(p.get("phase") or p["name"], p["start_s"], p["end_s"]) for p in manifest["phases"]]
    with trace.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream], phases, fingerprint


def prefix_length(ids):
    # Both V2 generators put hot-prefix tokens below 50,000 and synthetic
    # per-request suffix tokens in [50,000, 140,000).
    index = 0
    while index < len(ids) and ids[index] < 50_000:
        index += 1
    return index


def increase(rows, start_ms, end_ms, scale, seed):
    rng = random.Random(seed)
    result = []
    # A fractional multiplier is distributed across time, with error < 1
    # added request at any point within a phase.
    fraction = rng.random()
    for i, row in enumerate(rows):
        t = row["timestamp"]
        left = (rows[i - 1]["timestamp"] + t) / 2 if i else start_ms
        right = (rows[i + 1]["timestamp"] + t) / 2 if i + 1 < len(rows) else end_ms
        left, right = max(left, t - 250), min(right, t + 250)
        count = math.floor((i + 1) * (scale - 1) + fraction) - math.floor(i * (scale - 1) + fraction)
        result.append(row)
        ids = row["input_ids"]
        prefix = prefix_length(ids)
        for k in range(count):
            position = (k + 0.1 + 0.8 * rng.random()) / count
            timestamp = min(end_ms - 0.000001, left + (right - left) * position)
            suffix = rng.choices(range(50_000, 140_000), k=len(ids) - prefix)
            result.append(row | dict(
                timestamp=round(timestamp, 6), rid=f"{row['rid']}-p{k + 1}",
                input_ids=ids[:prefix] + suffix,
            ))
    return sorted(result, key=lambda r: r["timestamp"])


def describe(rows, seconds):
    inputs = [len(r["input_ids"]) for r in rows]
    outputs = [r["output_length"] for r in rows]
    return dict(
        requests=len(rows), rps=round(len(rows) / seconds, 3),
        in_mean=round(statistics.mean(inputs), 2),
        out_mean=round(statistics.mean(outputs), 2),
        output_tps=round(sum(outputs) / seconds, 2),
        shared_prefix_pct=round(100 * sum(prefix_length(r["input_ids"]) for r in rows) / sum(inputs), 2),
    )


def build(source, target, scale, mode, seed=4090):
    if not math.isfinite(scale) or scale <= 1:
        raise ValueError("A finite scale above 1 is required")
    rows, phases, source_hash = read_source(source)
    target.mkdir(parents=True)
    measures = []
    trace = target / "stream.jsonl"
    with trace.open("x", encoding="utf-8", newline="\n") as stream:
        for i, (name, start, end) in enumerate(phases):
            phase = [r for r in rows if start * 1000 <= r["timestamp"] < end * 1000]
            expanded = increase(phase, start * 1000, end * 1000, scale, seed + i)
            for row in expanded:
                stream.write(json.dumps(row, separators=(",", ":")) + "\n")
            measures.append(dict(name=name, start_s=start, end_s=end,
                                 original=describe(phase, end - start), expanded=describe(expanded, end - start)))
    manifest = dict(
        source=source.name, source_sha256=source_hash, cuda_graph=mode,
        arrival_scale=scale, rng_seed=seed, duration_seconds=phases[-1][2],
        requests=sum(p["expanded"]["requests"] for p in measures),
        trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), phases=measures,
    )
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def probe(args):
    from .observation import q
    from .run_chutes import CHUTES_DEFAULT, LiveServer
    from .traffic import Traffic

    rows, _, _ = read_source(args.source)
    start = 1000 * args.start
    end = start + 1000 * args.seconds
    source = [r for r in rows if start <= r["timestamp"] < end]
    trace_rows = increase(source, start, end, args.scale, 4090)
    target = args.root
    target.mkdir(parents=True)
    trace = target / "input.jsonl"
    with trace.open("x", encoding="utf-8") as stream:
        for row in trace_rows:
            stream.write(json.dumps(row | {"timestamp": round(row["timestamp"] - start + 1500, 6)},
                                    separators=(",", ":")) + "\n")
    config = dict(CHUTES_DEFAULT, schedule_policy=args.policy)
    limits = dict(chunked_prefill_size=1024, max_prefill_tokens=4096, max_running_requests=8)
    server = LiveServer(args.url, target, args.server_log, limits, args.lifecycle)
    try:
        info, _ = server.prepare(config)
        assert info["cuda_graph_backend_decode"] == info["cuda_graph_backend_prefill"] == "disabled"
        assert info["max_running_requests"] == 8 and info["max_total_tokens"] == 8192
        io = Traffic(server, target, 60, args.seconds + 1.5, request_timeout=80, max_workers=256)
        io.obs.history.capacity = 8192
        io.start(trace)
        io.finish()
        if io.fault.is_set() or io.success != len(trace_rows) or io.failed:
            raise RuntimeError(f"Replay incomplete {io.success}/{len(trace_rows)}: {io.reason}")
        if any(io.obs.admitted.keys() != x for x in (io.obs.finished.keys(), io.obs.requests.keys())):
            raise RuntimeError("Incomplete server-side lifecycle records")
        responses = list(io.obs.requests.values())
        req_events = sorted([(r.start, 1) for r in responses] + [(r.end, -1) for r in responses])
        inflight = peak = 0
        for _, delta in req_events:
            inflight += delta
            peak = max(peak, inflight)
        t1, t2 = 1.5, 1.5 + args.seconds
        samples = [v for v in io.obs.samples if t1 <= v["t"] < t2]
        queue = [v["waiting"] for v in samples]
        parts = ((t1, max(t2, max(r.end for r in responses) + 0.001)),)
        view = io.obs.view(parts, float("inf"))
        raw = view["e"]
        k, n = view["score"].counts["token"]
        normalized = [((r.times[0] - r.start) / (1 + r.length / 20_000)) for r in responses]
        result = dict(
            source=args.source.name, start=args.start, seconds=args.seconds, scale=args.scale,
            policy=args.policy, arrivals=len(trace_rows), output_demand=describe(trace_rows, args.seconds)["output_tps"],
            output_delivered=round(sum(t1 <= t < t2 for r in responses for t in r.times) / args.seconds, 2),
            queue_mean=round(statistics.mean(queue), 2), queue_p95=q(queue, .95),
            queue_peak=max(v["waiting"] for v in io.obs.samples),
            queue_pct=round(100 * sum(v >= 2 for v in queue) / len(queue), 1),
            slot_full_pct=round(100 * sum(v["running"] >= 8 for v in samples) / len(samples), 1),
            inflight_peak=peak, preemptions=len(io.obs.preempts),
            drain=round(max(0, max(r.end for r in responses) - t2), 2),
            j2=round(math.sqrt(statistics.mean(ttft * ttft for ttft in normalized)), 4),
            ttft95=round(1000 * q([r.times[0] - r.start for r in responses], .95), 1),
            ttft_bad_pct=round(100 * sum(ttft > 2 for ttft in normalized) / len(normalized), 2),
            itl_bad_pct=round(100 * k / n, 3) if n else None,
            itl99=round(raw["itl_p99"], 2) if raw["itl_p99"] is not None else None,
        )
        (target / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        server.cleanup(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("build")
    gen.add_argument("source", type=Path)
    gen.add_argument("target", type=Path)
    gen.add_argument("--scale", type=float, required=True)
    gen.add_argument("--mode", choices=["off"], default="off")
    gen.add_argument("--seed", type=int, default=4090)
    test = sub.add_parser("probe")
    test.add_argument("source", type=Path)
    test.add_argument("root", type=Path)
    test.add_argument("--start", type=float, required=True)
    test.add_argument("--seconds", type=float, default=22)
    test.add_argument("--scale", type=float, required=True)
    test.add_argument("--policy", choices=["fcfs", "hrrn", "spf", "lpm"], default="fcfs")
    test.add_argument("--url", default="http://127.0.0.1:30103")
    test.add_argument("--server-log", type=Path, required=True)
    test.add_argument("--lifecycle", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build(args.source, args.target, args.scale, args.mode, args.seed), indent=2))
    elif math.isfinite(args.scale) and args.scale >= 1:
        probe(args)
    else:
        parser.error("Probe scale must be finite and at least 1")


if __name__ == "__main__":
    main()
