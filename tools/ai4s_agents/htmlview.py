"""Static, self-contained HTML report (inline CSS/SVG/JS, no network). Style follows the W-alloy report; chart rules follow the dataviz
skill: fixed categorical order for agent types, status colours always with icon + label, single-axis burn bar, legend plus table views,
tooltips, light/dark selected (not inverted)."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Any

from . import STATES, TYPES, WHERES
from .overview import apply_filters, heartbeat_age_s, row_age_s, summarize
from .textview import fmt_dur, fmt_node_hours, fmt_nodes_gpus

E = html.escape

# Categorical slots 1-5 in fixed order (validated with the dataviz skill's validate_palette.py, light and dark).
TYPE_COLORS = {"monitor": ("#2a78d6", "#3987e5"), "infra": ("#eb6834", "#d95926"), "optimizer": ("#1baf7a", "#199e70"),
               "science": ("#eda100", "#c98500"), "helper": ("#e87ba4", "#d55181")}
# state -> (label, icon symbol, css colour var). Status colours are reserved for state and always ship with icon + label.
STATE_STYLE = {
    "running": ("running", "i-run", "--st-running"), "queued": ("queued", "i-queue", "--st-queued"),
    "waiting-approval": ("waiting for approval", "i-pause", "--st-warning"), "blocked": ("blocked", "i-block", "--st-serious"),
    "done": ("done", "i-check", "--st-good"), "failed": ("failed", "i-x", "--st-critical"),
    "not-started": ("not started", "i-circle", "--st-idle"), "unknown": ("unknown / not tracked", "i-unknown", "--st-idle"),
}
WHERE_LABEL = {"login": "login node", "lux_compute": "Lux compute node", "lux_k8s": "lux_k8s"}

CSS = """
:root{color-scheme:light;--bg:#f9f9f7;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#6b6963;--grid:#e1e0d9;--axis:#c3c2b7;--ring:rgba(11,11,11,.10);
--st-running:#0b0b0b;--st-queued:#52514e;--st-good:#0ca30c;--st-warning:#fab219;--st-serious:#ec835a;--st-critical:#d03b3b;--st-idle:#898781;
--b1:#1c5cab;--b2:#6da7ec;--b3:#cde2fb;--chip:#f0efec;--on-fill:#ffffff}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--bg:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#a09e96;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--st-running:#f0efec;--st-queued:#c3c2b7;--chip:#252523;--on-fill:#0b0b0b}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0d0d0d;--surface:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--muted:#a09e96;--grid:#2c2c2a;--axis:#383835;--ring:rgba(255,255,255,.10);--st-running:#f0efec;--st-queued:#c3c2b7;--chip:#252523;--on-fill:#0b0b0b}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1280px;margin:0 auto;padding:20px 20px 48px}
h1{font-size:22px;margin:0 0 2px}h2{font-size:16px;margin:0 0 8px}h3{font-size:13px;margin:14px 0 6px;color:var(--ink2);text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--ink2);margin:0 0 14px}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.card{background:var(--surface);border:1px solid var(--ring);border-radius:10px;padding:16px;margin:0 0 18px}
.banner{border:2px dashed var(--st-warning);background:var(--chip);border-radius:8px;padding:8px 12px;margin:0 0 12px;font-weight:600}
.tiles{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 12px}
.tile{min-width:118px;padding:8px 12px;border:1px solid var(--ring);border-radius:8px;background:var(--surface)}
.tile .n{font-size:26px;font-weight:650;line-height:1.1}.tile .l{display:flex;align-items:center;gap:5px;color:var(--ink2);font-size:12px}
svg.ic{width:14px;height:14px;flex:none}
.filters{display:flex;flex-wrap:wrap;gap:6px 18px;align-items:center;margin:0 0 10px}
.fgroup{display:flex;flex-wrap:wrap;gap:5px;align-items:center}.fgroup>span.fl{color:var(--ink2);font-size:12px;margin-right:2px}
button.chip{display:inline-flex;align-items:center;gap:5px;border:1px solid var(--axis);background:var(--surface);color:var(--ink);border-radius:999px;padding:3px 10px;font:inherit;font-size:12px;cursor:pointer}
button.chip[aria-pressed="true"]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
button.chip:focus-visible,button.reset:focus-visible,summary:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
button.chip .ct{color:inherit;opacity:.75}.dot{width:10px;height:10px;border-radius:50%;display:inline-block;border:1px solid var(--surface)}
button.reset{border:0;background:none;color:var(--ink2);text-decoration:underline;cursor:pointer;font:inherit;font-size:12px}
.shown{color:var(--ink2);font-size:12px;margin:0 0 6px}
table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:5px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{font-size:12px;color:var(--ink2);font-weight:600;border-bottom:1px solid var(--axis);white-space:nowrap}td.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.scroll{overflow-x:auto}tr.hide{display:none}
.st{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}.ty{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
.legend{display:flex;flex-wrap:wrap;gap:4px 16px;margin:6px 0;font-size:12px;color:var(--ink2)}.legend span{display:inline-flex;align-items:center;gap:5px}
.dag{overflow-x:auto;border:1px solid var(--grid);border-radius:8px;background:var(--surface)}
.dag text{font:11px ui-monospace,SFMono-Regular,Menlo,monospace;fill:var(--ink)}.dag .lane{font:600 11px system-ui,sans-serif;fill:var(--ink2)}
.dag .edge{fill:none;stroke:var(--axis);stroke-width:1.2}.dag .edge.hl{stroke:var(--ink);stroke-width:2}
.dag g.node{cursor:default}.dag g.node.dim{opacity:.22}.dag .lanebg{fill:none;stroke:var(--grid)}
.burn{margin:6px 0}.burn svg{width:100%;height:auto;display:block}.burn text{font:12px system-ui,sans-serif;fill:var(--ink)}.burn .mut{fill:var(--ink2)}
details{margin:8px 0}summary{cursor:pointer;color:var(--ink2)}
footer{color:var(--ink2);font-size:12px}footer ul{margin:4px 0 0 18px;padding:0}
.tip{position:fixed;z-index:9;pointer-events:none;background:var(--ink);color:var(--surface);padding:6px 9px;border-radius:6px;font-size:12px;max-width:340px;display:none;white-space:pre-line}
.theme{float:right}.warn{color:var(--ink);background:var(--chip);border-left:4px solid var(--st-serious);padding:4px 8px;margin:4px 0;font-size:12px}
@media print{.filters,.theme{display:none}body{background:#fff}}
"""

JS = """
(function(){
 var root=document.documentElement,tip=document.createElement('div');tip.className='tip';document.body.appendChild(tip);
 var tb=document.getElementById('themebtn');
 if(tb)tb.addEventListener('click',function(){var t=root.getAttribute('data-theme');root.setAttribute('data-theme',t==='dark'?'light':'dark');});
 function showTip(e,t){tip.textContent=t;tip.style.display='block';tip.style.left=Math.min(e.clientX+12,window.innerWidth-350)+'px';tip.style.top=(e.clientY+14)+'px';}
 document.querySelectorAll('[data-tip]').forEach(function(el){
  el.addEventListener('mousemove',function(e){showTip(e,el.getAttribute('data-tip'));});
  el.addEventListener('mouseleave',function(){tip.style.display='none';});
  el.addEventListener('focus',function(){var r=el.getBoundingClientRect();showTip({clientX:r.left,clientY:r.top},el.getAttribute('data-tip'));});
  el.addEventListener('blur',function(){tip.style.display='none';});
 });
 document.querySelectorAll('.ov').forEach(function(sec){
  var sel={type:new Set(),where:new Set(),state:new Set()};
  var rows=sec.querySelectorAll('tbody tr[data-type]'),nodes=sec.querySelectorAll('g.node'),shown=sec.querySelector('.shown');
  function apply(){
   var n=0;
   rows.forEach(function(r){var ok=['type','where','state'].every(function(k){return sel[k].size===0||sel[k].has(r.dataset[k]);});
    r.classList.toggle('hide',!ok);if(ok)n++;});
   nodes.forEach(function(g){var ok=['where','state'].every(function(k){return sel[k].size===0||sel[k].has(g.dataset[k]);});g.classList.toggle('dim',!ok);});
   shown.textContent=n+' of '+rows.length+' agents shown';
  }
  sec.querySelectorAll('button.chip').forEach(function(b){b.addEventListener('click',function(){
   var s=sel[b.dataset.group],v=b.dataset.value,on=!s.has(v);if(on)s.add(v);else s.delete(v);b.setAttribute('aria-pressed',on);apply();});});
  var rs=sec.querySelector('button.reset');
  if(rs)rs.addEventListener('click',function(){['type','where','state'].forEach(function(k){sel[k].clear();});
   sec.querySelectorAll('button.chip').forEach(function(b){b.setAttribute('aria-pressed','false');});apply();});
  sec.querySelectorAll('g.node').forEach(function(g){
   function hl(on){sec.querySelectorAll('path.edge[data-s="'+g.dataset.id+'"],path.edge[data-t="'+g.dataset.id+'"]').forEach(function(p){p.classList.toggle('hl',on);});}
   g.addEventListener('mouseenter',function(){hl(true);});g.addEventListener('mouseleave',function(){hl(false);});});
 });
})();
"""

SYMBOLS = """<svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
<symbol id="i-run" viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M6 4.5v7l6-3.5z" fill="var(--surface)"/></symbol>
<symbol id="i-queue" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.2" fill="none" stroke="currentColor" stroke-width="1.8"/><path d="M8 4.5V8l2.4 1.6" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></symbol>
<symbol id="i-pause" viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M6 5v6M10 5v6" stroke="#0b0b0b" stroke-width="2" stroke-linecap="round"/></symbol>
<symbol id="i-block" viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M8 4.2v4.4" stroke="#0b0b0b" stroke-width="2" stroke-linecap="round"/><circle cx="8" cy="11.4" r="1.1" fill="#0b0b0b"/></symbol>
<symbol id="i-check" viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M4.6 8.2l2.4 2.4 4.6-5" fill="none" stroke="#fff" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/></symbol>
<symbol id="i-x" viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="currentColor"/><path d="M5.2 5.2l5.6 5.6M10.8 5.2l-5.6 5.6" stroke="#fff" stroke-width="1.9" stroke-linecap="round"/></symbol>
<symbol id="i-circle" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.2" fill="none" stroke="currentColor" stroke-width="1.6" stroke-dasharray="2.6 2"/></symbol>
<symbol id="i-unknown" viewBox="0 0 16 16"><circle cx="8" cy="8" r="6.2" fill="none" stroke="currentColor" stroke-width="1.6"/><path d="M6.2 6.4a1.9 1.9 0 1 1 2.6 1.8c-.6.3-.8.7-.8 1.3" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/><circle cx="8" cy="11.6" r=".9" fill="currentColor"/></symbol>
</defs></svg>"""


def _icon(state: str, size: int = 14) -> str:
    _label, sym, var = STATE_STYLE[state]
    return f'<svg class="ic" style="color:var({var});width:{size}px;height:{size}px" aria-hidden="true"><use href="#{sym}"/></svg>'


def state_chip(state: str) -> str:
    return f'<span class="st">{_icon(state)}{E(STATE_STYLE[state][0])}</span>'


def type_chip(t: str) -> str:
    return f'<span class="ty"><span class="dot" style="background:var(--ty-{t})"></span>{E(t)}</span>'


def type_vars() -> str:
    light = "".join(f"--ty-{t}:{TYPE_COLORS[t][0]};" for t in TYPES)
    dark = "".join(f"--ty-{t}:{TYPE_COLORS[t][1]};" for t in TYPES)
    return (f":root{{{light}}}@media (prefers-color-scheme:dark){{:root:where(:not([data-theme=\"light\"])){{{dark}}}}}"
            f":root[data-theme=\"dark\"]{{{dark}}}")


def row_tip(r: dict, now: datetime) -> str:
    p, s = r["placement"], r["systems"]
    bits = [r["agent_id"], f"{r['type']} | {WHERE_LABEL[p['where']]} | {STATE_STYLE[r['state']][0]}"]
    if r.get("intent"):
        bits.append(r["intent"])
    if p.get("slurm_jobid"):
        bits.append(f"Slurm job {p['slurm_jobid']} ({r.get('slurm_state') or '?'}), partition {p.get('partition') or '?'}")
    if p.get("hosts"):
        bits.append("hosts: " + ", ".join(p["hosts"][:6]) + (" ..." if len(p["hosts"]) > 6 else ""))
    if r.get("waiting_on"):
        bits.append("waiting on: " + r["waiting_on"])
    if s.get("node_hours_consumed") is not None:
        bits.append(f"node-hours {s['node_hours_consumed']:.2f} consumed / {s.get('node_hours_reserved') or 0:.2f} reserved")
    if r["telemetry"].get("dir"):
        bits.append(f"telemetry: {r['telemetry']['source']} ({r['telemetry']['dir']})")
    sc = r["science"]
    if sc.get("n_outcomes"):
        bits.append(f"science: {sc['n_converged']}/{sc['n_outcomes']} converged" + (f", energy {sc['energy']:g}" if sc.get("energy") is not None else ""))
    return "\n".join(bits)


def tiles(rows: list[dict], burn: dict) -> str:
    summ = summarize(rows)
    order = [("total", None)] + [(s, s) for s in ("running", "queued", "waiting-approval", "blocked", "failed", "done", "not-started")]
    out = []
    for key, st in order:
        n = len(rows) if st is None else summ["state"].get(st, 0)
        if st is None:
            label = "agents"
            icon = ""
        else:
            label = STATE_STYLE[st][0]
            icon = _icon(st)
        out.append(f'<div class="tile"><div class="n">{n}</div><div class="l">{icon}{E(label)}</div></div>')
    out.append(f'<div class="tile"><div class="n">{burn["consumed_total"]:.1f}</div><div class="l">node-hours consumed</div></div>')
    return '<div class="tiles">' + "".join(out) + "</div>"


def filters(rows: list[dict]) -> str:
    def group(label: str, key: str, values, count) -> str:
        chips = []
        for v in values:
            n = count(v)
            if n == 0:
                continue
            mark = f'<span class="dot" style="background:var(--ty-{v})"></span>' if key == "type" else (_icon(v) if key == "state" else "")
            text = WHERE_LABEL.get(v, v) if key == "where" else (STATE_STYLE[v][0] if key == "state" else v)
            chips.append(f'<button type="button" class="chip" data-group="{key}" data-value="{E(v)}" aria-pressed="false">{mark}{E(text)} <span class="ct">{n}</span></button>')
        return f'<div class="fgroup" role="group" aria-label="Filter by {label}"><span class="fl">{label}</span>{"".join(chips)}</div>'
    return ('<div class="filters">'
            + group("type", "type", TYPES, lambda v: sum(r["type"] == v for r in rows))
            + group("where", "where", WHERES, lambda v: sum(r["placement"]["where"] == v for r in rows))
            + group("state", "state", STATES, lambda v: sum(r["state"] == v for r in rows))
            + '<button type="button" class="reset">reset filters</button></div>')


def agents_table(rows: list[dict], now: datetime) -> str:
    head = ("Agent", "Type", "Intent", "Where", "State", "Age", "Nodes/GPUs", "Node-hours (used/reserved)", "Last heartbeat")
    body = []
    for r in rows:
        age = fmt_dur(row_age_s(r, now))
        hb = heartbeat_age_s(r, now)
        hbt = "-" if hb is None else f"{fmt_dur(hb)} ago" + (" (stale)" if r["state"] == "running" and hb > 135 else "")
        wait = f'<div class="mono" style="color:var(--ink2)">{E(r["waiting_on"])}</div>' if r.get("waiting_on") else ""
        body.append(
            f'<tr data-type="{r["type"]}" data-where="{r["placement"]["where"]}" data-state="{r["state"]}" data-tip="{E(row_tip(r, now))}" tabindex="0">'
            f'<td class="mono">{E(r["agent_id"])}</td><td>{type_chip(r["type"])}</td><td>{E(r.get("intent") or "-")}</td>'
            f'<td>{E(WHERE_LABEL[r["placement"]["where"]])}</td><td>{state_chip(r["state"])}{wait}</td>'
            f'<td class="num">{age}</td><td class="num">{E(fmt_nodes_gpus(r))}</td><td class="num">{E(fmt_node_hours(r))}</td><td class="num">{E(hbt)}</td></tr>')
    return f'<div class="scroll"><table><thead><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


NODE_W, NODE_H, X_GAP, Y_GAP, LEFT, TOP, LANE_HEAD = 196, 26, 38, 8, 14, 8, 20


def dag_layout(stages: list[dict], edges: list[list[str]]) -> dict[str, Any]:
    """Layer = longest path from a source; lanes = where (login first). Returns node positions and the svg size."""
    ids = [s["id"] for s in stages]
    preds: dict[str, list[str]] = {i: [] for i in ids}
    for a, b in edges:
        preds[b].append(a)
    layer: dict[str, int] = {}

    def depth(i: str, stack: tuple = ()) -> int:
        if i in layer:
            return layer[i]
        if i in stack:  # cycles are rejected elsewhere; never loop here
            return 0
        layer[i] = 1 + max((depth(p, stack + (i,)) for p in preds[i]), default=-1)
        return layer[i]

    for i in ids:
        depth(i)
    lanes = [w for w in WHERES if any(s["where"] == w for s in stages)]
    pos: dict[str, tuple[int, int]] = {}
    lane_y: dict[str, tuple[int, int]] = {}
    y = TOP
    for w in lanes:
        members = [s for s in stages if s["where"] == w]
        slot: dict[int, int] = {}
        for s in members:
            k = slot.get(layer[s["id"]], 0)
            slot[layer[s["id"]]] = k + 1
            pos[s["id"]] = (LEFT + layer[s["id"]] * (NODE_W + X_GAP), y + LANE_HEAD + k * (NODE_H + Y_GAP))
        rows = max(slot.values(), default=1)
        h = LANE_HEAD + 4 + rows * (NODE_H + Y_GAP)
        lane_y[w] = (y, h)
        y += h + 8
    width = LEFT + (max(layer.values(), default=0) + 1) * (NODE_W + X_GAP)
    return {"pos": pos, "lanes": lane_y, "width": width, "height": y, "layer": layer}


def dag_svg(ov: dict) -> str:
    lay = dag_layout(ov["stages"], ov["edges"])
    pos = lay["pos"]
    parts = [f'<svg width="{lay["width"]}" height="{lay["height"]}" viewBox="0 0 {lay["width"]} {lay["height"]}" role="img" aria-label="Stage graph: {len(ov["stages"])} stages in {len(lay["lanes"])} lanes, coloured by state; the stage table below lists the same data">']
    for w, (y, h) in lay["lanes"].items():
        parts.append(f'<rect class="lanebg" x="2" y="{y}" width="{lay["width"] - 4}" height="{h}" rx="6"/><text class="lane" x="12" y="{y + 14}">{E(WHERE_LABEL[w])}</text>')
    for a, b in ov["edges"]:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        x1 += NODE_W
        y1 += NODE_H // 2
        y2 += NODE_H // 2
        parts.append(f'<path class="edge" data-s="{E(a)}" data-t="{E(b)}" d="M{x1},{y1} C{x1 + 24},{y1} {x2 - 24},{y2} {x2},{y2}"/>')
    for s in ov["stages"]:
        x, y = pos[s["id"]]
        label, _sym, var = STATE_STYLE[s["state"]]
        name = s["id"] if len(s["id"]) <= 25 else s["id"][:24] + "…"
        extra = " | needs approval" if s["needs_approval"] else ""
        tip = f'{s["id"]}\n{WHERE_LABEL[s["where"]]} | {label}{extra}\n{s.get("description") or ""}'
        dash = ' stroke-dasharray="4 3"' if s["state"] in ("unknown", "not-started") else ""
        parts.append(
            f'<g class="node" data-id="{E(s["id"])}" data-where="{s["where"]}" data-state="{s["state"]}" data-tip="{E(tip)}" tabindex="0">'
            f'<rect x="{x}" y="{y}" width="{NODE_W}" height="{NODE_H}" rx="5" fill="var(--surface)" stroke="var({var})" stroke-width="1.5"{dash}/>'
            f'<rect x="{x}" y="{y}" width="5" height="{NODE_H}" rx="2" fill="var({var})"/>'
            f'<svg x="{x + 10}" y="{y + 6}" width="14" height="14" style="color:var({var})"><use href="#{STATE_STYLE[s["state"]][1]}"/></svg>'
            f'<text x="{x + 28}" y="{y + 17}">{E(name)}</text>'
            + "</g>")
    parts.append("</svg>")
    return "".join(parts)


def stage_table(ov: dict) -> str:
    rows = "".join(f'<tr><td class="mono">{E(s["id"])}</td><td>{E(WHERE_LABEL[s["where"]])}</td><td>{E(s["mode"])}</td><td>{state_chip(s["state"])}</td>'
                   f'<td>{"yes" if s["needs_approval"] else ""}</td><td>{"declared" if s["blocked"] else ""}</td></tr>' for s in ov["stages"])
    return ('<details><summary>Stage table (same data as the graph)</summary><div class="scroll"><table><thead><tr><th>Stage</th><th>Where</th><th>Mode</th>'
            f'<th>State</th><th>needs_approval</th><th>blocked</th></tr></thead><tbody>{rows}</tbody></table></div></details>')


def burn_bar(ov: dict) -> str:
    b = ov["burn"]
    segs = [("consumed, finished jobs", b["consumed_done"], "var(--b1)", None), ("consumed, running jobs", b["consumed_running"], "var(--b2)", None),
            ("committed (queued and running jobs run to their limit)", b["committed_remaining"], "var(--b3)", "dash")]
    used = sum(v for _l, v, _c, _d in segs)
    cap = b.get("cap_node_hours")
    scale_max = max(cap or 0, used, 1.0)
    W, H, X0, X1, Y = 760, 72, 8, 752, 22
    span = X1 - X0
    parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Node-hour burn: {b["consumed_total"]:.1f} consumed, {b["committed_remaining"]:.1f} committed'
             + (f', cap {cap:g}' if cap else ', no cap set') + '">']
    parts.append(f'<rect x="{X0}" y="{Y}" width="{span}" height="26" rx="4" fill="none" stroke="var(--axis)"/>')
    x = float(X0)
    for label, v, fill, dash in segs:
        if v <= 0:
            continue
        w = max(v / scale_max * span, 3.0)
        parts.append(f'<rect x="{x:.1f}" y="{Y}" width="{max(w - 2, 1):.1f}" height="26" rx="4" fill="{fill}"'
                     + (' stroke="var(--b1)" stroke-dasharray="4 3"' if dash else "") + f' data-tip="{E(label)}: {v:.1f} node-hours" tabindex="0"/>')
        x += w
    if cap:
        cx = X0 + cap / scale_max * span
        parts.append(f'<line x1="{cx:.1f}" x2="{cx:.1f}" y1="{Y - 8}" y2="{Y + 34}" stroke="var(--ink)" stroke-width="2"/>'
                     f'<text x="{min(cx, X1):.1f}" y="{Y - 11}" text-anchor="end">cap {cap:g} node-hours</text>')
        if used > cap:
            parts.append(f'<g style="color:var(--st-critical)"><svg x="{X0}" y="2" width="14" height="14"><use href="#i-x"/></svg></g><text x="{X0 + 18}" y="14">over cap: {used:.1f} committed vs {cap:g}</text>')
    elif used > 0:
        parts.append(f'<text class="mut" x="{X1}" y="{Y - 11}" text-anchor="end">no cap set (pass --node-hour-cap): scale is the committed total</text>')
    else:
        parts.append(f'<text class="mut" x="{X1}" y="{Y - 11}" text-anchor="end">no cap set; no node-hours consumed or committed</text>')
    end_label = f"{scale_max:.1f} node-hours" if (cap or used > 0) else ""
    parts.append(f'<text class="mut" x="{X0}" y="{Y + 44}">0</text><text class="mut" x="{X1}" y="{Y + 44}" text-anchor="end">{end_label}</text></svg>')
    legend = "".join(f'<span><span class="dot" style="background:{c};{"border:1px dashed var(--b1);" if d else ""}"></span>{E(l)}: <b>{v:.1f}</b></span>' for l, v, c, d in segs)
    table = (f'<details><summary>Burn table view</summary><table><tbody>'
             + "".join(f"<tr><td>{E(l)}</td><td class='num'>{v:.2f}</td></tr>" for l, v, _c, _d in segs)
             + f"<tr><td>total consumed</td><td class='num'>{b['consumed_total']:.2f}</td></tr><tr><td>cap</td><td class='num'>{cap if cap else 'not set'}</td></tr></tbody></table></details>")
    return f'<div class="burn">{"".join(parts)}</div><div class="legend">{legend}</div>{table}'


def section(ov: dict, now: datetime, sid: str, banner: str | None = None, title: str | None = None) -> str:
    rows = ov["rows"]
    deps = "".join(f'<span class="st" style="margin-right:14px">{E(d["kind"])} endpoint <b>{E(d["binding"])}</b>'
                   + (f' hosted by {E(d["hosted_by"])}' if d.get("hosted_by") else "") + " (dependency, not a placement)</span>" for d in ov["dependencies"])
    state_legend = "".join(f"<span>{_icon(s)}{E(STATE_STYLE[s][0])}</span>" for s in STATES)
    type_legend = "".join(f"<span>{type_chip(t)}</span>" for t in TYPES)
    probs = "".join(f'<div class="warn">{E(p)}</div>' for p in ov["problems"])
    deps_html = f'<p class="sub">{deps}</p>' if deps else ""
    sources = "".join(
        f"<li>{E(s['name'])}: {E(s['detail'])}" + (f" ({E(s['ts'])})" if s.get("ts") else "") + (f" {E(json.dumps(s['found']))}" if s.get("found") else "")
        + (f" jobs={s['jobs']} unmatched={s['unmatched_jobs']}" if "jobs" in s else "") + "</li>" for s in ov["sources"])
    head = (f'<section class="ov card" id="{sid}" aria-labelledby="{sid}-h">'
            + (f'<div class="banner" role="note">{E(banner)}</div>' if banner else "")
            + f'<h2 id="{sid}-h">{E(title or ("Agents: " + ov["campaign"]))}</h2>'
            f'<p class="sub">campaign <b>{E(ov["campaign"])}</b> on <b>{E(ov["site"])}</b> | generated {E(ov["generated"])} | engine pin '
            f'<span class="mono">{E(ov["engine_commit"][:8])}</span></p>')
    return (head + tiles(rows, ov["burn"]) + probs + deps_html + filters(rows)
            + f'<p class="shown" aria-live="polite">{len(rows)} of {len(rows)} agents shown</p>' + agents_table(rows, now)
            + f'<div class="legend" aria-label="legend: type">{type_legend}</div>'
            + "<h3>Stages by lane (graph)</h3>" + f'<div class="dag">{dag_svg(ov)}</div>'
            + f'<div class="legend" aria-label="legend: state">{state_legend}</div>' + stage_table(ov)
            + "<h3>Node-hour burn vs campaign cap</h3>" + burn_bar(ov)
            + "<h3>Sources</h3><ul class='mono'>" + sources + "</ul></section>")


def render(ov: dict, now: datetime, sample_ov: dict | None = None, sample_note: str | None = None, sample_now: datetime | None = None) -> str:
    """One HTML document: the live/dry-run section and, optionally, a clearly labelled SAMPLE section built from fixtures."""
    main = section(ov, now, "live", None, f"Agents: {ov['campaign']}" + (" (dry run: nothing running)" if not any(r["state"] in ("running", "queued") for r in ov["rows"]) else ""))
    sample = ""
    if sample_ov is not None:
        sample = section(sample_ov, sample_now or now, "sample", "SAMPLE: built from test fixtures (invented job ids, not live data). It shows what the running, done, failed and waiting states look like.",
                         "SAMPLE: running, done, failed and waiting states")
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>Agent overview: {E(ov["campaign"])}</title><style>{CSS}{type_vars()}</style></head><body>{SYMBOLS}<main>'
            '<button id="themebtn" class="chip theme" type="button">light / dark</button>'
            f'<h1>Agent overview</h1><p class="sub">Which agents exist, what they do, where they run and what they cost. Read-only; research and engineering use only.</p>'
            f'{main}{sample}'
            f'<footer><p>Generated {E(ov["generated"])} (UTC) by <span class="mono">python -m ai4s_agents</span>. Times from Slurm are converted from the cluster local zone to UTC. '
            'Agent scope in v1: agents declared in campaign.yaml <span class="mono">agents:</span> plus one implicit stage agent per Slurm job. '
            'Ignite hosts the LLM deployments: shown as a dependency (LLM endpoint), never as a placement.'
            + (f' {E(sample_note)}' if sample_note else '') + f'</p></footer></main><script>{JS}</script></body></html>')
