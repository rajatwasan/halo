import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from forecaster.agent.endpoint import ChatEndpoint

REPLY = {
    "choices": [
        {
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c0", "type": "function", "function": {"name": "search", "arguments": '{"query": "x"}'}}
                ],
            }
        }
    ]
}


@pytest.fixture
def server():
    """A local endpoint that answers each POST from ``state["statuses"]`` (HTTP codes, then 200 with REPLY)."""
    state = {"statuses": [], "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            state["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            status = state["statuses"].pop(0) if state["statuses"] else 200
            payload = json.dumps(REPLY if status == 200 else {"error": "busy"}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["url"] = f"http://127.0.0.1:{httpd.server_address[1]}/v1/"
    yield state
    httpd.shutdown()


def test_endpoint_returns_sdk_shaped_response(server):
    client = ChatEndpoint(server["url"], api_key="k")
    response = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}], seed=1)
    call = response.choices[0].message.tool_calls[0]
    assert (call.id, call.function.name, json.loads(call.function.arguments)) == ("c0", "search", {"query": "x"})
    (request,) = server["requests"]
    assert request["path"] == "/v1/chat/completions"
    assert request["auth"] == "Bearer k"
    assert request["body"] == {"model": "m", "messages": [{"role": "user", "content": "hi"}], "seed": 1}


def test_endpoint_sends_no_auth_without_key(server):
    ChatEndpoint(server["url"]).chat.completions.create(model="m", messages=[])
    assert server["requests"][0]["auth"] is None


def test_endpoint_retries_rate_limits_and_server_errors(server):
    server["statuses"] = [429, 503]
    response = ChatEndpoint(server["url"], backoff=0).chat.completions.create(model="m", messages=[])
    assert response.choices[0].message.tool_calls[0].id == "c0"
    assert len(server["requests"]) == 3


def test_endpoint_raises_on_client_error_without_retry(server):
    server["statuses"] = [400]
    with pytest.raises(RuntimeError, match="HTTP 400"):
        ChatEndpoint(server["url"], backoff=0).chat.completions.create(model="m", messages=[])
    assert len(server["requests"]) == 1


def test_endpoint_gives_up_after_max_attempts(server):
    server["statuses"] = [503] * 5
    with pytest.raises(RuntimeError, match="HTTP 503"):
        ChatEndpoint(server["url"], max_attempts=3, backoff=0).chat.completions.create(model="m", messages=[])
    assert len(server["requests"]) == 3


def test_endpoint_refuses_zero_attempts():
    with pytest.raises(ValueError):
        ChatEndpoint("http://localhost/v1", max_attempts=0)
