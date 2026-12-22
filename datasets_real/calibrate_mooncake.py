"""Run all calibration arms on the verified single-worker loopback service.

This file is appended to the earlier probe transport and prepare_mooncake.py
when executed remotely. The caller supplies compressed, anonymized source rows.
"""

import signal

RATES = (Decimal(".65"), Decimal(".70"), Decimal(".75"))
DURATION = 180
WINDOWS = {"toolagent": 1500, "conversation": 600}
ALTERNATIVES = {
    "toolagent": ENVELOPE | {"schedule_policy": "lpm", "chunked_prefill_size": 2048,
                            "radix_eviction_policy": "lfu"},
    "conversation": ENVELOPE | {"chunked_prefill_size": 2048},
}


def apply_config(config):
    body = dict(config)
    body["new_schedule_policy"] = body.pop("schedule_policy")
    with http("/schedule_policy_switch", body, timeout=20) as response:
        answer = json.load(response)
    if not answer.get("success") or answer.get("new_config") != body:
        raise RuntimeError(f"Configuration rejected: {answer}")
    effective = runtime_info()
    if any(effective.get(k) != value for k, value in config.items()):
        raise RuntimeError("Worker did not confirm effective configuration")


def idle_gate():
    check_envelope(require_policy=False)
    counts = set()
    for _ in range(5):
        state = load()
        if state["num_running_reqs"] or state["num_waiting_reqs"]:
            raise RuntimeError("Endpoint is handling requests")
        counts.add(state["total_prefill_uncached_tokens"])
        time.sleep(1)
    if len(counts) != 1:
        raise RuntimeError("Endpoint observed incoming traffic")


def run_rate(rows, directory, rate):
    results = {}
    for name, start in WINDOWS.items():
        stream = directory / f"{name}_{rate}.jsonl"
        with stream.open("x", encoding="utf-8", newline="\n") as file:
            stage = write_stage(file, rows[name], name, "calibration", start, DURATION, 0, rate)
        for arm, config in (("baseline", ENVELOPE), ("alternative", ALTERNATIVES[name])):
            print(json.dumps(dict(event="start", rate_scale=float(rate), trace=name,
                                  arm=arm, scheduled=stage["requests"], config=config)), flush=True)
            apply_config(config)
            flush()
            measured = replay(stream)
            result = dict(event="run", rate_scale=float(rate), trace=name, arm=arm,
                          stage=stage, config=config) | measured
            print(json.dumps(result), flush=True)
            results[(name, arm)] = result
    return results


def rate_status(results):
    if any(r["success"] != r["stage"]["requests"] or r["errors"] for r in results.values()):
        return "errors"
    if not any(guard_triggered(results[(name, "baseline")]) for name in WINDOWS):
        return "quiet"
    return "complete"


def guard_triggered(row):
    return ((row["sse_itl_p99_ms"] or 0) > 100
            or (row["ttft_guard_count"] / max(1, row["ttft_guard_total"])) > .05)


def calibrate(payload):
    rows = json.loads(gzip.decompress(base64.b64decode(payload)))
    idle_gate()
    for signum in (signal.SIGHUP, signal.SIGTERM):
        signal.signal(signum, lambda *_: (_ for _ in ()).throw(SystemExit("Termination requested")))
    with tempfile.TemporaryDirectory(prefix="mooncake-calibration-") as path:
        directory = Path(path)
        try:
            rate = RATES[1]
            results = run_rate(rows, directory, rate)
            status = rate_status(results)
            if status == "errors":
                rate = RATES[0]
                results = run_rate(rows, directory, rate)
            elif status == "quiet":
                rate = RATES[2]
                results = run_rate(rows, directory, rate)
                if rate_status(results) == "errors":
                    rate = RATES[1]
            print(json.dumps(dict(event="selection", rate_scale=float(rate),
                                  measured_final_status=rate_status(results),
                                  probe_rate=float(results[("toolagent", "baseline")]["rate_scale"]))), flush=True)
        finally:
            apply_config(ENVELOPE)
            flush()
            now = runtime_info()
            print(json.dumps(dict(event="restored", flush_ack=True,
                                  config={k: now[k] for k in ENVELOPE},
                                  active_tokens=load()["num_active_tokens"])), flush=True)
