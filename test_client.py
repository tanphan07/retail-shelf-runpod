"""Client to test and benchmark the live RunPod Serverless Retail Shelf endpoint."""

from __future__ import annotations

import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

API_KEY = Path.home().joinpath(".runpod/api_key").read_text().strip()


def call_endpoint(endpoint_id: str, payload: dict, timeout_s: int = 300) -> dict:
    url = f"https://api.runpod.ai/v2/{endpoint_id}/runsync"
    req = urllib.request.Request(
        url,
        data=json.dumps({"input": payload}).encode(),
        headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        data = json.loads(r.read().decode())
    # Poll if async job id returned due to cold start > 90s
    if data.get("status") in {"IN_QUEUE", "IN_PROGRESS"}:
        job_id = data["id"]
        status_url = f"https://api.runpod.ai/v2/{endpoint_id}/status/{job_id}"
        while time.perf_counter() - t0 < timeout_s:
            time.sleep(2.0)
            sreq = urllib.request.Request(status_url, headers={"Authorization": f"Bearer {API_KEY}"})
            with urllib.request.urlopen(sreq, timeout=30) as sr:
                data = json.loads(sr.read().decode())
            if data.get("status") not in {"IN_QUEUE", "IN_PROGRESS"}:
                break
    data["client_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return data


def main():
    endpoint_id = sys.argv[1]
    img_paths = sys.argv[2:] or [
        "/home/tanpv/PythonVSCode/CountingAnything/retail_bench/data/sku110k_val15/images/sku110k_val_000.jpg",
        "/home/tanpv/PythonVSCode/CountingAnything/retail_bench/data/sku110k_val15/images/sku110k_val_001.jpg",
    ]
    for idx, p in enumerate(img_paths):
        b64 = base64.b64encode(Path(p).read_bytes()).decode()
        res = call_endpoint(endpoint_id, {"image_base64": b64, "mode": "detect_all", "query": "product", "return_embeddings": False})
        out = res.get("output") or {}
        print(
            f"[Run {idx + 1}] status={res.get('status')} | wall={res.get('client_wall_ms')} ms "
            f"| delay={res.get('delayTime')} ms | exec={res.get('executionTime')} ms "
            f"| count={out.get('count')} | tokens={out.get('output_tokens')} | detect_ms={out.get('detect_ms')}"
        )


if __name__ == "__main__":
    main()
