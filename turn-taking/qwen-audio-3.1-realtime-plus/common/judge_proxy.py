#!/usr/bin/env python3
"""OpenAI-compatible proxy for LLM judge requests.

The proxy forwards /v1/models and /v1/chat/completions to an upstream
OpenAI-compatible server. The model field can be rewritten through
config.judge.rewrite. Each chat request is logged to results/judge_proxy.log.

Usage:
    python common/judge_proxy.py --config config/smart_turn_v2.yaml
"""

import argparse
import asyncio
import json
import os
import sys

import aiohttp
from aiohttp import web

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from infer_common import append_log, load_config, project_root_from_config


def build_app(cfg_judge: dict, log_path: str) -> web.Application:
    rewrite_map = dict(cfg_judge["rewrite"])
    upstream = str(cfg_judge["base_url"]).rstrip("/")

    async def proxy_models(request: web.Request) -> web.Response:
        async with aiohttp.ClientSession() as http:
            async with http.get(f"{upstream}/models") as r:
                return web.json_response(await r.json(), status=r.status)

    async def proxy_chat(request: web.Request) -> web.Response:
        body = await request.json()
        original_model = body.get("model")
        target_model = rewrite_map.get(original_model, cfg_judge["model"])

        fwd = dict(body)
        fwd["model"] = target_model

        headers = {"Content-Type": "application/json"}
        if cfg_judge.get("api_key"):
            headers["Authorization"] = f"Bearer {os.path.expandvars(str(cfg_judge['api_key']))}"

        async with aiohttp.ClientSession() as http:
            async with http.post(
                f"{upstream}/chat/completions", json=fwd, headers=headers
            ) as r:
                text = await r.text()
                append_log(
                    log_path,
                    json.dumps(
                        {
                            "from": original_model,
                            "to": target_model,
                            "status": r.status,
                            "resp_len": len(text),
                        },
                        ensure_ascii=False,
                    ),
                )
                return web.Response(text=text, status=r.status, content_type="application/json")

    async def proxy_passthrough(request: web.Request) -> web.Response:
        """Pass through other /v1/* requests."""
        body = await request.read()
        headers = {"Content-Type": request.content_type or "application/json"}
        if cfg_judge.get("api_key"):
            headers["Authorization"] = f"Bearer {os.path.expandvars(str(cfg_judge['api_key']))}"
        async with aiohttp.ClientSession() as http:
            async with http.request(
                request.method, f"{upstream}{request.rel_url.path}", data=body, headers=headers
            ) as r:
                return web.Response(
                    text=await r.text(), status=r.status, content_type="application/json"
                )

    app = web.Application()
    app.router.add_get("/v1/models", proxy_models)
    app.router.add_post("/v1/chat/completions", proxy_chat)
    app.router.add_route("*", "/v1/{tail:.*}", proxy_passthrough)
    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg_judge = cfg["judge"]
    proxy = cfg_judge["proxy"]
    results_dir = os.path.join(project_root_from_config(args.config), "results")
    log_path = os.path.join(results_dir, "judge_proxy.log")
    os.makedirs(results_dir, exist_ok=True)

    app = build_app(cfg_judge, log_path)
    print(
        f"[judge_proxy] listening on {proxy['host']}:{proxy['port']} "
        f"→ upstream {cfg_judge['base_url']} (model={cfg_judge['model']})"
    )
    print(f"[judge_proxy] rewrite map: {cfg_judge['rewrite']}")
    print(f"[judge_proxy] log: {log_path}")
    print(
        "[judge_proxy] run eval with: "
        f"OPENAI_BASE_URL=http://{proxy['host']}:{proxy['port']}/v1 "
        "OPENAI_API_KEY=local-proxy"
    )
    web.run_app(app, host=proxy["host"], port=int(proxy["port"]))


if __name__ == "__main__":
    main()
