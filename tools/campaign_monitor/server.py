"""HTTP front of the store: POST /api/events, GET /api/events, GET /api/campaigns, and the dashboard at /."""

from __future__ import annotations

import argparse
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from campaign_monitor import TOKEN_HEADER
from campaign_monitor.omnistat import OmnistatSampler
from campaign_monitor.run_dir import AgentsWriter, OverviewPoller, TelemetryImporter
from campaign_monitor.store import Store

STATIC = Path(__file__).parent / "static"
MAX_BODY = 16 * 1024 * 1024


def make_handler(store: Store, token: str | None) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: object) -> None:
            self._send(code, json.dumps(obj, separators=(",", ":")).encode())

        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = parse_qs(url.query)
            if url.path == "/":
                self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/campaigns":
                self._json(200, store.campaigns())
            elif url.path == "/api/events":
                try:
                    after = int(query.get("after", ["0"])[0])
                except ValueError:
                    return self._json(400, {"error": "after must be an integer"})
                self._json(200, store.after(query.get("campaign", [""])[0], after))
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/events":
                return self._json(404, {"error": "not found"})
            if token and not hmac.compare_digest(self.headers.get(TOKEN_HEADER) or "", token):
                return self._json(401, {"error": "bad token"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if not 0 <= length <= MAX_BODY:
                self.close_connection = True
                return self._json(413, {"error": "body too large or length missing"})
            try:
                batch = json.loads(self.rfile.read(length) or b"[]")
            except ValueError:
                return self._json(400, {"error": "body is not JSON"})
            stored, refused = store.append(batch if isinstance(batch, list) else [batch])
            self._json(200, {"ok": True, "stored": stored, "refused": refused[:5]})

        def log_message(self, *args: object) -> None:
            pass

    return Handler


def serve(root: str, host: str, port: int, token: str | None = None, run_dir: str | None = None, campaign: str | None = None,
          campaign_yaml: str | None = None, use_slurm: bool = True) -> ThreadingHTTPServer:
    store = Store(root)
    if run_dir and campaign:
        writer = AgentsWriter(run_dir)
        for ev in store.events.get(campaign, []):
            writer.handle(ev, write=False)
        store.listeners.append(lambda ev: writer.handle(ev) if ev["campaign"] == campaign else None)
        TelemetryImporter(run_dir, campaign, store).start()
        OmnistatSampler(run_dir, campaign, store).start()
        if campaign_yaml:
            OverviewPoller(campaign_yaml, run_dir, campaign, store, use_slurm=use_slurm).start()
    server = ThreadingHTTPServer((host, port), make_handler(store, token))
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="campaign_monitor", description=__doc__)
    p.add_argument("--root", default=os.environ.get("AI4S_MONITOR_ROOT", "monitor-events"), help="directory for the event logs")
    p.add_argument("--host", default="127.0.0.1", help="bind address; other hosts can post only when this is not loopback")
    p.add_argument("--port", type=int, default=8900)
    p.add_argument("--token", default=os.environ.get("AI4S_MONITOR_TOKEN"), help="required on POST when set")
    p.add_argument("--run-dir", default=os.environ.get("AI4S_RUN_DIR"), help="Studio run dir: import its telemetry and outcome.json, write its agents.jsonl")
    p.add_argument("--campaign", default=os.environ.get("AI4S_MONITOR_CAMPAIGN"), help="campaign the run dir belongs to")
    p.add_argument("--campaign-yaml", help="campaigns/<name>/campaign.yaml: also post the agent overview (stage graph, outcome.json counts)")
    p.add_argument("--no-slurm", action="store_true", help="the overview does not call squeue/sacct")
    a = p.parse_args(argv)
    if bool(a.run_dir) != bool(a.campaign):
        p.error("--run-dir and --campaign go together")
    if a.campaign_yaml and not a.run_dir:
        p.error("--campaign-yaml needs --run-dir")
    server = serve(a.root, a.host, a.port, a.token, a.run_dir, a.campaign, a.campaign_yaml, not a.no_slurm)
    print(f"campaign monitor on http://{a.host}:{server.server_port}/ (events under {a.root})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
