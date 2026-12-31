#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Measure short-prompt saturation and KV pressure on one idle Qwen4 replica.

Workload adapted from lingjia-Yu/kernvane at f004697, script 31. A repeated
prompt favors speculative decoding. Use separate traffic for serving claims.
"""

import argparse
import asyncio
import json
import math
import statistics
import time
from collections.abc import AsyncIterable
from pathlib import Path

PROMPT = "Answer in detail and continue explaining step by step. " + " ".join(
    ["The quick brown fox jumps over the lazy dog."] * 8
)
OUTPUT_TOKENS = 512
WARMUP = 10
WINDOW = 30


async def count_stream(lines: AsyncIterable[bytes], deadline: float) -> int:
    """Check the complete response, counting only IDs received before deadline."""
    total = counted = 0
    usage = finish = None
    async for line in lines:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            if finish != "length" or total != OUTPUT_TOKENS or usage != total:
                raise ValueError(
                    f"Invalid completion: finish={finish}, ids={total}, usage={usage}"
                )
            return counted
        received = time.perf_counter()
        event = json.loads(data)
        if "error" in event:
            raise ValueError("Server error in completion stream")
        if event.get("usage"):
            usage = event["usage"]["completion_tokens"]
        for choice in event["choices"]:
            ids = choice.get("token_ids") or []
            if (
                not isinstance(ids, list)
                or any(type(token) is not int for token in ids)
                or (choice.get("text") and not ids)
            ):
                raise ValueError("Missing or malformed token_ids")
            # A speculative iteration can return several IDs in one SSE event.
            total += len(ids)
            if received < deadline:
                counted += len(ids)
            finish = choice.get("finish_reason") or finish
    raise ValueError("Missing [DONE] in completion stream")


def parse_metrics(text: str) -> dict[str, float]:
    """Read the aggregate gauges for a single replica, ignoring per-reason series."""
    names = (
        "num_requests_running",
        "num_requests_waiting",
        "kv_cache_usage_perc",
        "num_preemptions_total",
    )
    result = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        name = line[5:].split("{", 1)[0].split(" ", 1)[0]
        if name not in names:
            continue
        if name in result:
            raise ValueError(f"Multiple series for {name}, expected one replica")
        value = float(line.split()[-1])
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid metric {name}")
        result[name] = value
    if len(result) != len(names):
        raise ValueError("Required vLLM gauges missing from /metrics")
    return result


async def metrics(session):
    async with session.get("/metrics") as response:
        return parse_metrics(await response.text())


async def measure(session, model: str, clients: int, seconds: int):
    body = {
        "model": model,
        "prompt": PROMPT,
        "max_tokens": OUTPUT_TOKENS,
        "temperature": 0.0,
        "seed": 20261213,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    before = await metrics(session)
    samples = []
    deadline = time.perf_counter() + seconds

    async def worker():
        count = 0
        while time.perf_counter() < deadline:
            async with session.post("/v1/completions", json=body) as response:
                count += await count_stream(response.content, deadline)
        return count

    async def sample():
        while time.perf_counter() < deadline:
            await asyncio.sleep(1)
            if time.perf_counter() < deadline:
                samples.append(await metrics(session))

    # Stop admitting new requests at the deadline. Drain and validate every
    # already-started request before the next window. Fail the run on any error.
    async with asyncio.TaskGroup() as group:
        workers = [group.create_task(worker()) for _ in range(clients)]
        group.create_task(sample())
    after = await metrics(session)
    if after["num_preemptions_total"] != before["num_preemptions_total"]:
        raise ValueError("Preemption or counter reset during the window")
    tokens = sum(worker_task.result() for worker_task in workers)
    if not tokens or not samples:
        raise ValueError("Empty measurement window")
    return {
        "tokens": tokens,
        "tok_s": tokens / seconds,
        "samples": len(samples),
        "median_running": statistics.median(x["num_requests_running"] for x in samples),
        "median_waiting": statistics.median(x["num_requests_waiting"] for x in samples),
        "median_kv_fraction": statistics.median(
            x["kv_cache_usage_perc"] for x in samples
        ),
    }


async def run(args):
    import aiohttp

    results = []
    async with aiohttp.ClientSession(
        base_url=f"http://127.0.0.1:{args.port}",
        timeout=aiohttp.ClientTimeout(total=120),
        raise_for_status=True,
    ) as session:
        async with session.get("/v1/models") as response:
            models = (await response.json())["data"]
        if args.model not in {item["id"] for item in models}:
            raise ValueError("Unexpected served model")
        current = await metrics(session)
        if current["num_requests_running"] or current["num_requests_waiting"]:
            raise RuntimeError("Expected an idle, dedicated server")
        for clients in args.clients:
            runs = []
            for _ in range(args.rounds):
                await measure(session, args.model, clients, WARMUP)
                runs.append(await measure(session, args.model, clients, WINDOW))
                print(
                    f"C{clients} round {len(runs)}: {runs[-1]['tok_s']:.2f} tok/s",
                    flush=True,
                )
            rate = statistics.median(r["tok_s"] for r in runs)
            results.append({"clients": clients, "median_tok_s": rate, "windows": runs})
            print(f"C{clients} median: {rate:.2f} tok/s", flush=True)
    return {
        "model": args.model,
        "output_tokens": OUTPUT_TOKENS,
        "warmup_s": WARMUP,
        "window_s": WINDOW,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 8, 16, 32])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    if args.rounds < 1 or not all(1 <= n <= 32 for n in args.clients):
        parser.error("Use positive rounds and 1 to 32 clients")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Choose a new output file in an existing directory")
    report = asyncio.run(run(args))
    with args.output.open("x") as fp:
        json.dump(report, fp, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    main()
