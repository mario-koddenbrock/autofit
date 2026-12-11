"""Local Anthropic-API shim in front of the HTW vLLM gateway, so Claude Code can run Autofit's agent on Qwen.

The gateway (LiteLLM over vLLM) takes Anthropic Messages requests but rejects some of the message
order Claude Code sends ("System message must be at the beginning"). This shim makes the request
order acceptable: every system text is moved into the top-level `system` field, and any message
whose role is not user or assistant is folded into the first user message. Nothing else changes.

Each request is logged as a shape only (roles, block types, counts; never contents or keys).

Usage:
    LITELLM_API_KEY=... python tools/qwen_anthropic_shim.py --port 8787
    ANTHROPIC_BASE_URL=http://127.0.0.1:8787 ANTHROPIC_AUTH_TOKEN=unused claude -p ... --model qwen3.8-27b
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

GATEWAY = os.environ.get("LOCAL_LLM_ANTHROPIC_URL", "https://f2ki-h100-1.f2.htw-berlin.de:11435")


def _text_of(content):
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return content if isinstance(content, list) else []


def fix_request(body: dict) -> dict:
    """Return a copy of the request with system text at the top and only user/assistant messages."""
    system_blocks = []
    if "system" in body:
        system_blocks.extend(_text_of(body["system"]))
    messages, pending = [], []
    for msg in body.get("messages", []):
        role = msg.get("role")
        if role == "system":
            system_blocks.extend(_text_of(msg.get("content")))
        elif role in ("user", "assistant"):
            messages.append({"role": role, "content": msg.get("content")})
        else:
            pending.append(msg)
    if pending:
        extra = []
        for msg in pending:
            extra.extend(_text_of(msg.get("content")))
        if messages and messages[0]["role"] == "user":
            messages[0]["content"] = _text_of(messages[0]["content"]) + extra
        else:
            messages.insert(0, {"role": "user", "content": extra})
    out = dict(body)
    out["messages"] = messages
    if system_blocks:
        out["system"] = system_blocks
    else:
        out.pop("system", None)
    return out


def shape(body: dict) -> str:
    msgs = body.get("messages", [])
    roles = [m.get("role", "?") for m in msgs]
    kinds = sorted({b.get("type", "str") if isinstance(b, dict) else "str"
                    for m in msgs for b in _text_of(m.get("content"))})
    sys_n = len(_text_of(body.get("system"))) if "system" in body else 0
    return (f"model={body.get('model')} messages={len(msgs)} roles={roles[:6]}"
            f" block_types={kinds} system_blocks={sys_n} tools={len(body.get('tools') or [])}")


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        fixed = fix_request(body)
        print(f"[shim] {self.path} {shape(body)} -> fixed roles={[m['role'] for m in fixed['messages'][:6]]}",
              file=sys.stderr, flush=True)
        key = os.environ.get("LITELLM_API_KEY", "")
        req = urllib.request.Request(
            GATEWAY + self.path,
            data=json.dumps(fixed).encode(),
            headers={"x-api-key": key, "anthropic-version": self.headers.get("anthropic-version", "2023-06-01"),
                     "content-type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                status, payload = resp.status, resp.read()
        except urllib.error.HTTPError as e:
            status, payload = e.code, e.read()
        print(f"[shim] gateway status {status}", file=sys.stderr, flush=True)
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    if not os.environ.get("LITELLM_API_KEY"):
        sys.exit("LITELLM_API_KEY is not set")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"[shim] listening on 127.0.0.1:{args.port} -> {GATEWAY}", file=sys.stderr, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
