"""Loopback fakes for running the real agent CLIs offline: the Messages API (the Claude
CLI), the Responses API (codex, as a custom model provider) and an MCP server at
``/mcp`` that records the bearers it gets. Stdlib only: the docker smoke sends this
file into the image ahead of its probe.
"""

import json
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

# The Messages API answers by whose request it is, from the system prompt: the main
# agent walks ``steps`` and the subagent ``sub_steps`` before it reports, and anything
# else ends its turn.
MAIN, SUB, REPORT = "MAIN_MARK", "SUB_MARK", "SUBAGENT_REPORT"
_USAGE = {"input_tokens": 5, "output_tokens": 1}

type ToolCall = tuple[str, dict[str, Any]]
# A tool call, or one made from the texts of the tool results the agent has had so far;
# a step that makes None ends the agent's turn.
type Step = ToolCall | Callable[[list[str]], ToolCall | None]


class Loopback(ThreadingHTTPServer):
    """Serves from a daemon thread on a free loopback port until ``shutdown``."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.steps: list[Step] = []
        self.sub_steps: list[Step] = []
        # Each agent's tool results so far, as (is_error, text), and the messages of its
        # latest request, keyed MAIN or SUB.
        self.tool_results: dict[str, list[tuple[bool, str]]] = {}
        self.messages: dict[str, list[dict[str, Any]]] = {}
        self.codex_shell: str | None = None  # a command codex runs once, then it answers
        self.codex_answer = "DONE"
        self.codex_shell_output: str | None = None
        self.mcp_auth: set[str] = set()
        self.mcp_text = "pong"  # what the MCP server's one tool returns
        threading.Thread(target=self.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def codex_provider_toml(self) -> str:
        """The config.toml table naming this server as codex's ``loopback`` provider."""
        return (
            f'\n[model_providers.loopback]\nname = "loopback"\n'
            f'base_url = "{self.url}/v1"\nwire_api = "responses"\n'
        )

    def message(self, body: dict[str, Any]) -> tuple[list[dict[str, Any]], str]:
        system = json.dumps(body.get("system", ""))
        results = [
            (bool(block.get("is_error")), _text(block.get("content")))
            for message in body.get("messages", [])
            if isinstance(message.get("content"), list)
            for block in message["content"]
            if block.get("type") == "tool_result"
        ]
        agent = MAIN if MAIN in system else SUB if SUB in system else None
        steps = {MAIN: self.steps, SUB: self.sub_steps}.get(agent or "", [])
        if agent is not None:
            self.tool_results[agent] = results
            self.messages[agent] = body.get("messages", [])
        step = steps[len(results)] if len(results) < len(steps) else None
        call = step([text for _, text in results]) if callable(step) else step
        if call is not None:
            name, args = call
            call_id = f"toolu_{len(results)}" if agent == MAIN else f"toolu_sub_{len(results)}"
            return [{"type": "tool_use", "id": call_id, "name": name, "input": args}], "tool_use"
        return [{"type": "text", "text": REPORT if SUB in system else "DONE"}], "end_turn"

    def response_item(self, body: dict[str, Any]) -> dict[str, Any]:
        outputs = [i for i in body.get("input", []) if i.get("type") == "function_call_output"]
        if outputs:
            self.codex_shell_output = str(outputs[-1].get("output"))
        elif self.codex_shell is not None:
            arguments = json.dumps({"cmd": self.codex_shell})
            return {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "exec_command",
                "arguments": arguments,
            }
        text = {"type": "output_text", "text": self.codex_answer, "annotations": []}
        return {"type": "message", "role": "assistant", "id": "msg_1", "content": [text]}


def _text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content)


def _sse(events: list[dict[str, Any]]) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def _message_events(blocks: list[dict[str, Any]], stop: str) -> list[dict[str, Any]]:
    message = {"id": "msg", "type": "message", "role": "assistant", "model": "m", "content": []}
    events: list[dict[str, Any]] = [
        {"type": "message_start", "message": {**message, "stop_reason": None, "usage": _USAGE}}
    ]
    for i, block in enumerate(blocks):
        tool = block["type"] == "tool_use"
        start = {**block, "input": {}} if tool else {"type": "text", "text": ""}
        delta = (
            {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
            if tool
            else {"type": "text_delta", "text": block["text"]}
        )
        events += [
            {"type": "content_block_start", "index": i, "content_block": start},
            {"type": "content_block_delta", "index": i, "delta": delta},
            {"type": "content_block_stop", "index": i},
        ]
    return [
        *events,
        {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": _USAGE},
        {"type": "message_stop"},
    ]


def _response_events(item: dict[str, Any]) -> list[dict[str, Any]]:
    usage = {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6}
    return [
        {"type": "response.created", "response": {"id": "resp_1"}},
        {"type": "response.output_item.done", "item": item},
        {"type": "response.completed", "response": {"id": "resp_1", "usage": usage}},
    ]


class _Handler(BaseHTTPRequestHandler):
    server: Loopback

    def log_message(self, *args: Any) -> None:
        pass

    def _send(self, code: int, body: bytes = b"", ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self) -> None:
        self._send(200)

    def do_GET(self) -> None:
        self._send(405)

    def do_DELETE(self) -> None:
        self._send(200)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))) or b"{}")
        if self.path.startswith("/mcp"):
            self._mcp(body)
        elif self.path.startswith("/v1/responses"):
            item = self.server.response_item(body)
            self._send(200, _sse(_response_events(item)), "text/event-stream")
        elif "count_tokens" in self.path:
            self._send(200, b'{"input_tokens": 5}')
        else:
            blocks, stop = self.server.message(body)
            if body.get("stream"):
                self._send(200, _sse(_message_events(blocks, stop)), "text/event-stream")
            else:
                reply = {"type": "message", "role": "assistant", "content": blocks, "usage": _USAGE}
                self._send(200, json.dumps({**reply, "id": "m", "stop_reason": stop}).encode())

    def _mcp(self, msg: dict[str, Any]) -> None:
        self.server.mcp_auth.add(self.headers.get("Authorization", ""))
        if msg.get("id") is None:
            self._send(202)
            return
        version = msg.get("params", {}).get("protocolVersion", "2025-06-18")
        result = {
            "initialize": {
                "protocolVersion": version,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "stub", "version": "0"},
            },
            "tools/list": {
                "tools": [
                    {"name": "ping", "description": "ping", "inputSchema": {"type": "object"}}
                ]
            },
            "tools/call": {
                "content": [{"type": "text", "text": self.server.mcp_text}],
                "isError": False,
            },
        }.get(msg.get("method", ""), {})
        self._send(200, json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}).encode())
