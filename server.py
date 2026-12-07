from __future__ import annotations

import os
import json
import socket
import threading
import webbrowser
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import urlparse

from agent import SecurityAgent

BASE_DIR = Path(__file__).resolve().parent
INDEX_FILE = BASE_DIR / "index.html"
AGENT = SecurityAgent()


class AgentRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        print(f"[Server] {self.address_string()} - {format % args}")

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, file_path: Path) -> None:
        if not file_path.exists():
            self._send_json({"error": "index.html not found"}, HTTPStatus.NOT_FOUND)
            return
        body = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            self._send_html(INDEX_FILE)
        elif path == "/api/info":
            self._send_json({
                "peas": AGENT.PEAS,
                "environment": AGENT.ENVIRONMENT_PROPERTIES,
                "propositions": AGENT.kb.PROPOSITIONS,
                "rules": [asdict(r) for r in AGENT.kb.rules],
                "memory": AGENT.memory,
                "history": AGENT.history,
            })
        elif path == "/api/truth-table":
            self._send_json(AGENT.generate_truth_table())
        else:
            self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(content_length) if content_length > 0 else b"{}"
            data = json.loads(raw_body.decode("utf-8"))
        except (ValueError, json.JSONDecodeError):
            self._send_json({"error": "Invalid JSON payload"}, HTTPStatus.BAD_REQUEST)
            return

        try:
            if path == "/api/evaluate":
                source_ip = str(data.get("source_ip", "192.168.1.50"))
                percepts = {
                    "F": bool(data.get("F", False)),
                    "U": bool(data.get("U", False)),
                    "C": bool(data.get("C", False)),
                    "M": bool(data.get("M", False)),
                }
                decision = AGENT.perceive_and_act(source_ip, percepts)
                self._send_json({
                    "decision": asdict(decision),
                    "memory": AGENT.memory,
                    "history": AGENT.history,
                })
            elif path == "/api/reset-memory":
                AGENT.reset_memory()
                self._send_json({"status": "ok", "memory": AGENT.memory, "history": AGENT.history})
            else:
                self._send_json({"error": "Endpoint not found"}, HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)


def find_available_port(start_port: int = 8000, max_tries: int = 15) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return 0


def main() -> None:
    env_port = os.environ.get("PORT")
    if env_port:
        # وضع الاستضافة (Cloud)
        host = "0.0.0.0"
        port = int(env_port)
    else:
        # وضع التشغيل المحلي على جهازك
        host = "127.0.0.1"
        port = find_available_port(8000)

    server = ThreadingHTTPServer((host, port), AgentRequestHandler)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}"

    print("=" * 60)
    print("  Smart Security AI Agent - Web Dashboard")
    print(f"  Running on: {url}")
    print("=" * 60)

    if not env_port:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Server] Shutting down cleanly...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()