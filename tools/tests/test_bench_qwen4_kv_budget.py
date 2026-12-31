# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Regression tests for the Qwen4 steady-state client."""

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "bench_qwen4_kv_budget.py"
_SPEC = importlib.util.spec_from_file_location("bench_qwen4_kv_budget", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


def event(**fields):
    return b"data: " + json.dumps(fields).encode() + b"\n"


async def stream(*lines):
    for line in lines:
        yield line


DONE = b"data: [DONE]\n"
USAGE = event(choices=[], usage={"completion_tokens": bench.OUTPUT_TOKENS})
LAST = event(choices=[{"finish_reason": "length", "token_ids": [2]}])
COMPLETE = event(choices=[{"token_ids": [1] * 512, "finish_reason": "length"}])


def test_speculative_chunk_and_drain(monkeypatch):
    # Multiple IDs can share one text chunk. The last token lands on the
    # deadline and only contributes to the full-response validation.
    clock = iter([0.1, 0.9, 1.0, 1.1])
    monkeypatch.setattr(
        bench, "time", SimpleNamespace(perf_counter=lambda: next(clock))
    )
    first = event(choices=[{"token_ids": [1, 2, 3], "text": "abc"}])
    rest = event(choices=[{"token_ids": [4] * (bench.OUTPUT_TOKENS - 4)}])
    lines = stream(b"\n", first, rest, LAST, USAGE, DONE)
    assert asyncio.run(bench.count_stream(lines, 1.0)) == bench.OUTPUT_TOKENS - 1


@pytest.mark.parametrize(
    "lines",
    [
        [event(choices=[{"text": "missing IDs"}]), DONE],
        [event(choices=[{"token_ids": ["bad"]}]), DONE],
        [event(error={"message": "failed"})],
        [LAST, USAGE, DONE],
        [
            event(choices=[{"token_ids": [1] * 512, "finish_reason": "stop"}]),
            USAGE,
            DONE,
        ],
        [COMPLETE, DONE],
        [COMPLETE, USAGE],
        [COMPLETE, event(choices=[], usage={"completion_tokens": 511}), DONE],
    ],
)
def test_invalid_stream_is_not_scored(lines):
    with pytest.raises(ValueError):
        asyncio.run(bench.count_stream(stream(*lines), float("inf")))


METRICS = """
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running{engine="0",model_name="example"} 8.0
vllm:num_requests_waiting 24
vllm:num_requests_waiting_by_reason{reason="capacity"} 24
vllm:kv_cache_usage_perc 9.55e-1
vllm:num_preemptions_total 0
"""


def test_read_single_replica_gauges():
    assert bench.parse_metrics(METRICS) == {
        "num_requests_running": 8,
        "num_requests_waiting": 24,
        "kv_cache_usage_perc": 0.955,
        "num_preemptions_total": 0,
    }


@pytest.mark.parametrize(
    "text",
    [
        METRICS.replace("vllm:num_requests_waiting 24", ""),
        METRICS + "vllm:num_requests_running 1\n",
        METRICS.replace("9.55e-1", "NaN"),
    ],
)
def test_incomplete_or_ambiguous_gauges(text):
    with pytest.raises(ValueError):
        bench.parse_metrics(text)


def test_busy_server_is_rejected_before_sending_requests():
    pytest.importorskip("aiohttp")
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def check():
        async def models(_):
            return web.json_response({"data": [{"id": "qwen4"}]})

        async def metrics(_):
            return web.Response(text=METRICS)

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_get("/metrics", metrics)
        async with TestServer(app) as server:
            args = SimpleNamespace(
                port=server.port, model="qwen4", clients=[8], rounds=1
            )
            with pytest.raises(RuntimeError, match="idle"):
                await bench.run(args)

    asyncio.run(check())
