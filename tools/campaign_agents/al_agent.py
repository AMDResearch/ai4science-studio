"""AL agent: decides what happens after each AL cycle's uncertainty check (owner rules, 2026-12-08).

AL_MIN_UNC stays 0.02 eV/A. After a check (uq calibrate / uq check) the agent records the cycle and decides:
  continue  the check passed: next cycle with the start budget (AL_N_SELECT, AL_MAX_DFT of al-agent-lux.yaml);
  grow      the check failed: next cycle with AL_MAX_DFT x grow.factor (AL_N_SELECT with it), repeated until it passes;
  stop      a limit is reached (failed cycles in a row, ceiling, total DFT cap, or more labels stop lowering the
            missed fraction): AL ends and the workflow moves on with the best qualified MLIP so far.
The decision is written to OUTPUT_DIR/agents/al-agent/next-cycle.env (exported AL_N_SELECT, AL_MAX_DFT, AL_DECISION)
and decisions.jsonl. Plain code: no LLM decides, and no physics or threshold setting is touched.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import yaml

from .agent_log import AgentLog
from .jsonl import append_jsonl, read_jsonl

MONITORS = ["uq check of the fixed AL_MIN_UNC 0.02 on the cycle's new labels (missed fraction)",
            "DFT labels bought this cycle and in total", "AL_N_SELECT / AL_MAX_DFT budget and its limits",
            "trend of the missed fraction over grown cycles"]


class ALAgent:
    def __init__(self, campaign_dir: Path, output_dir: Path):
        self.campaign_dir = Path(campaign_dir)
        self.cfg_path = self.campaign_dir / "config" / "al-agent-lux.yaml"
        self.cfg = yaml.safe_load(self.cfg_path.read_text())
        floor, lpf = int(self.cfg["min_frames_per_cycle"]), int(self.cfg["grow"]["labels_per_frame"])
        start = self.cfg["start"]
        if int(start["n_select"]) < floor or int(start["max_dft"]) < floor * lpf:
            raise ValueError(f"al-agent-lux.yaml: start budget is below min_frames_per_cycle {floor} "
                             f"(needs n_select >= {floor} and max_dft >= {floor * lpf})")
        if int(self.cfg["grow"]["max_dft_ceiling"]) < int(start["max_dft"]):
            raise ValueError("al-agent-lux.yaml: max_dft_ceiling is below the start max_dft")
        self.root = Path(output_dir) / "agents" / "al-agent"
        self.log = self.root / "decisions.jsonl"
        self.output_dir = Path(output_dir)

    def history(self) -> list[dict]:
        return read_jsonl(self.log)

    def current(self) -> dict:
        """Budget of the next cycle: the last decision, or the start values."""
        h = self.history()
        if h and h[-1]["decision"] in ("continue", "grow"):
            return {"n_select": h[-1]["next_n_select"], "max_dft": h[-1]["next_max_dft"]}
        return {"n_select": int(self.cfg["start"]["n_select"]), "max_dft": int(self.cfg["start"]["max_dft"])}

    def select_cycle(self, campaign_data: dict, *, use_llm: bool) -> dict:
        """Choose only a tier/temperature pair explicitly allowed by campaign policy."""
        policy = self.cfg["cycle_selection"]
        allowed = [(int(tier), int(temp)) for tier in policy["allowed_tiers"]
                   for temp in policy["allowed_temperatures_K"]]
        fallback = {"tier_sites": int(policy["fallback"]["tier_sites"]),
                    "temperature_K": int(policy["fallback"]["temperature_K"]),
                    "reason": "configured fallback"}
        if (fallback["tier_sites"], fallback["temperature_K"]) not in allowed:
            raise ValueError("AL cycle-selection fallback is not in the allowed grid")
        choice = fallback
        if use_llm:
            from . import llm
            prompt = (f"Choose one AL tier and temperature from exactly these allowed pairs: {allowed}. "
                      "Prefer the smallest tier that represents the target alloy, then the lowest temperature "
                      "that is relevant to the next approved campaign question. Never return a value outside the list.")
            try:
                proposed = llm.propose_json(
                    campaign_data, "active_learning",
                    "Select one allowed AL configuration. This is a scheduling choice only; do not change physics settings. "
                    "Follow pillar P11 and scientific pillar S14: choose tiers for representative coverage, not maximum "
                    "DFT label throughput. Do not repeatedly choose small cells for convenience; include 1,024-atom "
                    "structures in the campaign coverage. The recorded 40 Ry scaling is only a resource-planning "
                    "reference; do not extrapolate it to production settings without measurements.",
                    prompt + " Include a rationale for how this choice contributes to cell-size coverage.",
                    campaign_dir=self.campaign_dir)
                candidate = {"tier_sites": int(proposed["tier_sites"]),
                             "temperature_K": int(proposed["temperature_K"]),
                             "reason": str(proposed.get("reason", "LLM selection")),
                             "pillars": proposed.get("pillars", []),
                             "pillars_sha256": proposed.get("_pillars_sha256")}
                if (candidate["tier_sites"], candidate["temperature_K"]) in allowed:
                    choice = candidate
                else:
                    choice["llm_rejected"] = "choice outside configured grid"
            except Exception as exc:  # noqa: BLE001 - deterministic fallback preserves progress
                choice["llm_fallback"] = f"{type(exc).__name__}: {exc}"
        choice.update({"cycle": len(self.history()) + 1, "allowed": [list(x) for x in allowed]})
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "cycle-selection.json").write_text(json.dumps(choice, indent=2, sort_keys=True) + "\n")
        from . import lessons
        lessons.record(self.output_dir, "active_learning", "tier_choice", outcome=choice.get("reason", "")[:40],
                       tier_sites=choice.get("tier_sites"), temperature_K=choice.get("temperature_K"))
        return choice

    def stopped(self) -> bool:
        h = self.history()
        return bool(h) and h[-1]["decision"] == "stop"

    def decide(self, check: dict, *, dft_used: int, ensemble: str) -> dict:
        """check: the uq check of this cycle (missed_fraction, fails, ...); dft_used: DFT labels this cycle bought."""
        if self.stopped():
            raise RuntimeError("AL is stopped; the workflow has moved on")
        g, s = self.cfg["grow"], self.cfg["stop"]
        h = self.history()
        budget = self.current()
        total = sum(r["dft_used"] for r in h) + int(dft_used)
        failed_streak = 1 + _streak(h) if check["fails"] else 0
        reason, decision = "", "continue"
        nxt = {"n_select": int(self.cfg["start"]["n_select"]), "max_dft": int(self.cfg["start"]["max_dft"])}
        if check["fails"]:
            decision = "grow"
            max_dft = min(int(g["max_dft_ceiling"]), int(math.ceil(budget["max_dft"] * float(g["factor"]))))
            nxt = {"max_dft": max_dft, "n_select": max(int(self.cfg["min_frames_per_cycle"]),
                                                       max_dft // int(g["labels_per_frame"]))}
            reason = f"check failed ({check['missed_fraction']:.0%} missed): collect more DFT"
            fails = [r for r in h if r["check_fails"]][-int(s["patience"]):]
            if failed_streak >= int(s["max_failed_cycles"]):
                decision, reason = "stop", f"{failed_streak} failed checks in a row (limit {s['max_failed_cycles']})"
            elif budget["max_dft"] >= int(g["max_dft_ceiling"]):
                decision, reason = "stop", f"AL_MAX_DFT already at the ceiling {g['max_dft_ceiling']}"
            elif total >= int(s["total_dft_cap"]):
                decision, reason = "stop", f"total DFT labels {total} reached the cap {s['total_dft_cap']}"
            elif len(fails) >= int(s["patience"]) and (
                    fails[0]["missed_fraction"] - check["missed_fraction"] < float(s["min_improvement"])):
                decision = "stop"
                reason = (f"more labels stopped helping: missed fraction {fails[0]['missed_fraction']:.0%} -> "
                          f"{check['missed_fraction']:.0%} over {len(fails)} grown cycles")
        elif total >= int(s["total_dft_cap"]):
            decision, reason = "stop", f"total DFT labels {total} reached the cap {s['total_dft_cap']}"
        else:
            reason = "check passed"
        row = {
            "at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "cycle": len(h) + 1,
            "ensemble": ensemble, "check_fails": bool(check["fails"]), "missed_fraction": check["missed_fraction"],
            "n_above_target": check.get("n_above_target"), "dft_used": int(dft_used), "dft_total": total,
            "budget": budget, "decision": decision, "reason": reason,
            "node_hours_next_cycle": float(self.cfg["node_hours_per_cycle"]) if decision != "stop" else 0.0,
            "next_n_select": nxt["n_select"] if decision != "stop" else None,
            "next_max_dft": nxt["max_dft"] if decision != "stop" else None,
        }
        append_jsonl(self.log, row)
        from . import lessons
        lessons.record(self.output_dir, "active_learning", "cycle_decision", outcome=decision,
                       dft_used=int(dft_used), dft_total=total, n_above_target=check.get("n_above_target"),
                       missed_fraction=check.get("missed_fraction"), fails=bool(check.get("fails")))
        self._write_env(row)
        limits = {**self.cfg["stop"], "ceiling": g["max_dft_ceiling"]}
        AgentLog(self.output_dir, "al", MONITORS, campaign_dir=self.campaign_dir).write(
            row["cycle"], subject=f"ensemble {ensemble}", observations={
                "uq_check": {k: check.get(k) for k in ("n_labels", "n_above_target", "n_missed", "missed_fraction",
                                                         "max_missed_fraction", "threshold", "fails")},
                "budget_this_cycle": budget, "dft_used_this_cycle": int(dft_used), "dft_total": total,
                "failed_checks_in_a_row": failed_streak, "limits": limits},
            decision=decision if decision == "stop" else
            f"{decision}: next cycle AL_N_SELECT={row['next_n_select']}, AL_MAX_DFT={row['next_max_dft']}",
            reason=reason,
            rules=[{"rule": "fixed AL_MIN_UNC skips at most max_missed of frames above the target",
                    "threshold": check.get("max_missed_fraction"), "observed": check.get("missed_fraction"),
                    "passed": not check["fails"]},
                   {"rule": "failed checks in a row", "threshold": limits["max_failed_cycles"],
                    "observed": failed_streak, "passed": failed_streak < int(limits["max_failed_cycles"])},
                   {"rule": "total DFT labels", "threshold": limits["total_dft_cap"], "observed": total,
                    "passed": total < int(limits["total_dft_cap"])},
                   {"rule": "labels this cycle within the ceiling", "threshold": limits["ceiling"],
                    "observed": budget["max_dft"], "passed": budget["max_dft"] <= int(limits["ceiling"])}],
            alternatives=["continue", "grow (more DFT next cycle)", "stop (move on with the best qualified MLIP)"],
            inputs=[self.log, self.cfg_path],
            actions=[f"wrote {self.root / 'next-cycle.env'}", f"appended to {self.log}"],
            pillars=["P2", "P5", "P6", "P7"])
        return row

    def _write_env(self, row: dict) -> None:
        lines = [f"# Written by the AL agent, cycle {row['cycle']}: {row['decision']} ({row['reason']}).",
                 f"export AL_DECISION={row['decision']}"]
        if row["decision"] != "stop":
            lines += [f"export AL_N_SELECT={row['next_n_select']}", f"export AL_MAX_DFT={row['next_max_dft']}"]
        else:
            lines += ["# AL stopped: the workflow continues with the best qualified MLIP (OUTPUT_DIR/current-model.env)."]
        (self.root / "next-cycle.env").write_text("\n".join(lines) + "\n")


def _streak(history: list[dict]) -> int:
    n = 0
    for r in reversed(history):
        if not r["check_fails"]:
            break
        n += 1
    return n
