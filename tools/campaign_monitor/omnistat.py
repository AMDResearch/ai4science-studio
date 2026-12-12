"""Read per-GPU samples from a running job's user-mode Omnistat database and store them as `omnistat.sample` events."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from campaign_monitor.run_dir import epoch

METRICS = {"util": "rocm_utilization_percentage", "power": "rocm_average_socket_power_watts", "mem": "rocm_vram_used_percentage", "temp": "rocm_temperature_celsius"}


def fetch(vm, query, start, end, step, timeout=10):
    q = urllib.parse.urlencode({"query": query, "start": start, "end": end, "step": step})
    with urllib.request.urlopen(f"{vm}/api/v1/query_range?{q}", timeout=timeout) as r:
        return json.load(r)["data"]["result"]


def collect(vm, start, end, step):
    """{timestamp: {"node/card": {util, power, mem, temp}}} for the range."""
    out = {}
    for key, name in METRICS.items():
        for series in fetch(vm, name, start, end, step):
            m = series["metric"]
            host = (m.get("instance") or m.get("host") or "?").split(":")[0].split(".")[0]
            for ts, value in series["values"]:
                cell = out.setdefault(float(ts), {}).setdefault(f"{host}/{m.get('card', '0')}", {})
                cell[key] = max(cell.get(key, 0.0), round(float(value), 1))
    return out


class OmnistatSampler(threading.Thread):
    """Follows the jobs that tools/hpc/telemetry.sh started Omnistat for; a job is sampled only while its database answers."""

    def __init__(self, run_dir, campaign, store, period=10.0, window=900.0):
        super().__init__(daemon=True)
        self.root, self.campaign, self.store, self.period, self.window = Path(run_dir) / "telemetry", campaign, store, period, window
        self.state_file = store.root / campaign / "omnistat-offsets.json"
        self.last = json.loads(self.state_file.read_text()) if self.state_file.exists() else {}
        self.warned = set()

    def jobs(self):
        """Jobs with an Omnistat `start` event and no `end` yet."""
        out = []
        for path in sorted(self.root.glob("[0-9]*/events.jsonl")):
            start = None
            for line in path.read_text(errors="replace").splitlines():
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if e.get("event") == "start" and e.get("source") == "omnistat":
                    start = e
                elif e.get("event") == "end":
                    start = None
            if start:
                out.append(start)
        return out

    def poll(self, now=None):
        now = time.time() if now is None else now
        stored = 0
        for job in self.jobs():
            jobid, step = str(job.get("slurm_jobid")), max(float(job.get("interval_s") or 10), 5.0)
            host = job.get("vm_host") or (job.get("hosts") or ["localhost"])[0]
            begin = max(self.last.get(jobid, epoch(job["ts"])) + step, now - self.window)
            end = now - float(job.get("push_s") or 300) - 2 * step  # each node pushes its cached samples once per push interval
            if end <= begin:
                continue
            try:
                samples = collect(f"http://{host}:{job.get('port', 9090)}", begin, end, step)
            except (OSError, ValueError, KeyError) as e:
                if jobid not in self.warned:
                    self.warned.add(jobid)
                    print(f"omnistat samples for job {jobid}: {e}", flush=True)
                continue
            if samples:
                self.store.append([{"campaign": self.campaign, "ts": ts, "source": "omnistat", "kind": "omnistat.sample", "job": jobid,
                                    "stage": job.get("stage_id"), "data": {"gpus": samples[ts]}} for ts in sorted(samples)])
                self.last[jobid] = max(samples)
                stored += len(samples)
        if stored:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(self.last))
        return stored

    def run(self):
        while True:
            try:
                self.poll()
            except OSError as e:
                print(f"omnistat sampler: {e}", flush=True)
            time.sleep(self.period)
