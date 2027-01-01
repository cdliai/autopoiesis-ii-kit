#!/usr/bin/env python3
"""
Project AUTOPOIESIS II — Terminal Observer Client (v2.1 / v2.0 compatible).

Connects to:
  HTTP: http://127.0.0.1:8092
  WS  : ws://127.0.0.1:8092/ws/telemetry

Interactive commands:
  <text>          Send utterance to POST /interact
  compare <text>  Side-by-side isolated neutral POST /compare_baseline
  sleep           Trigger POST /sleep (GenerativeSleepLoRA + rank-4 + AUTOPO02 save)
  wipe            Trigger POST /wipe (clear transient text, preserve non-textual memory)
  reset           Trigger POST /reset (clean birth W_0=0, new genesis lineage hash)
  status          Print current GET /status snapshot
  quit / exit     Disconnect cleanly
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any, Dict, Optional

import httpx
import websockets

BADGE_MAP = {1: "X (attraction)", 0: "¬X (indifferent)", -1: "X̄ (opposition)"}


def backbone_badge(backbone: Optional[str]) -> str:
    if backbone == "v20_base":
        return "v2.0"
    if backbone == "v21_abliterated":
        return "v2.1"
    if backbone == "v211_abliterated":
        return "v2.1.1"
    return str(backbone or "v2.1.1")


def format_telemetry_line(t: Dict[str, Any]) -> str:
    bb = backbone_badge(t.get("backbone"))
    tri_code = int(t.get("trivalent_code", 0))
    badge = t.get("trivalent_label") or BADGE_MAP.get(tri_code, "¬X").split(" ")[0]
    slp = " SLEEP" if t.get("sleeping") else ""
    lh = str(t.get("lineage_hash", ""))[:10]
    return (
        f"[{bb} TELEM t={t.get('tick', 0):04d}{slp}] "
        f"E={t.get('E_t', 0.0):.3f}  R=Q/A={t.get('R_t', 0.0):.3f}  "
        f"tri=[{badge}] v={t.get('v_som', 0.0):+.2f}  "
        f"tau={t.get('tau_mean', 1.0):.4f}  sleep_fro={t.get('sleep_lora_fro_norm', 0.0):.4f}  "
        f"||z||={t.get('z_norm', 0.0):.3f}  I/Θ={t.get('ignition_I', 0.0):.2f}/{t.get('theta_ign', 1.1):.2f}  "
        f"hash={lh}"
    )


def print_event(ev: Dict[str, Any]) -> None:
    kind = ev.get("kind", "")
    inner = (ev.get("inner") or "").strip()
    speak = (ev.get("speak") or "").strip()
    if kind == "[INNER]":
        print(f"  [INNER] {inner}")
    elif kind == "[SILENT <|yield|>]":
        if inner:
            print(f"  [INNER] {inner}")
        print("  [SILENT <|yield|>]")
    elif kind == "[SPEAK]":
        if inner:
            print(f"  [INNER] {inner}")
        print(f"  [SPEAK] {speak}")
    elif kind == "[SLEEP]":
        print(f"  [SLEEP] {inner}")


async def telemetry_listener(ws_url: str, stop_evt: asyncio.Event, show_ticks: bool) -> None:
    last_event_ts: Optional[float] = None
    while not stop_evt.is_set():
        try:
            async with websockets.connect(ws_url, open_timeout=5.0) as ws:
                while not stop_evt.is_set():
                    msg = await asyncio.wait_for(ws.recv(), timeout=5.0)
                    snap = json.loads(msg)
                    if show_ticks:
                        print(format_telemetry_line(snap), flush=True)
                    ev = snap.get("event")
                    if isinstance(ev, dict) and ev.get("ts") != last_event_ts:
                        last_event_ts = ev.get("ts")
                        if ev.get("kind") in ("[INNER]", "[SLEEP]"):
                            print_event(ev)
        except asyncio.TimeoutError:
            continue
        except Exception as exc:
            if stop_evt.is_set():
                break
            print(f"[WS disconnected: {exc}; retrying in 2s...]", file=sys.stderr, flush=True)
            await asyncio.sleep(2.0)


async def interactive_loop(base_url: str, ws_url: str, show_ticks: bool) -> int:
    stop_evt = asyncio.Event()
    ws_task = asyncio.create_task(telemetry_listener(ws_url, stop_evt, show_ticks=show_ticks))

    print(f"AUTOPOIESIS II Observer -> {base_url} (WS: {ws_url})")
    print("Commands: <text> | compare <text> | sleep | wipe | reset | status | quit")

    loop = asyncio.get_running_loop()
    async with httpx.AsyncClient(base_url=base_url, timeout=120.0) as client:
        try:
            h = await client.get("/health")
            hj = h.json()
            bb = backbone_badge(hj.get("backbone"))
            print(f"Connected [{bb}]: {hj}")
        except Exception as exc:
            print(f"Warning: /health unreachable ({exc})")

        try:
            while not stop_evt.is_set():
                line = await loop.run_in_executor(None, lambda: input("you> "))
                cmd = line.strip()
                if not cmd:
                    continue
                low = cmd.lower()
                if low in ("quit", "exit", "q"):
                    break
                if low == "status":
                    r = await client.get("/status")
                    d = r.json()
                    print(format_telemetry_line(d))
                    print(
                        f"  backbone={d.get('backbone')} ({backbone_badge(d.get('backbone'))}) "
                        f"mode={d.get('runtime_mode')} slots={d.get('active_somatic_slots')} "
                        f"gen={d.get('generation')} tau=[{d.get('tau_min', 1.0):.4f}, {d.get('tau_max', 1.0):.4f}] "
                        f"ep_buf={d.get('waking_episodes_len')} txt_buf={d.get('waking_text_buffer_len')} "
                        f"traj_buf={d.get('waking_trajectories_len', 0)}"
                    )
                elif low == "wipe":
                    r = await client.post("/wipe")
                    print(f"  [WIPE] {json.dumps(r.json(), ensure_ascii=False)}")
                elif low == "sleep":
                    r = await client.post("/sleep", json={"steps": 20, "lr": 1e-3, "dt_sleep_sec": 3600.0})
                    d = r.json()
                    bb = backbone_badge(d.get("backbone"))
                    lora_s = ""
                    if isinstance(d.get("sleep_lora"), dict):
                        sl = d["sleep_lora"]
                        lora_s = (
                            f" lora_ep={sl.get('episodes_used', 0)}"
                            f" lora_nll={sl.get('nll_start', 0):.3f}->{sl.get('nll_end', 0):.3f}"
                            f" sleep_fro={d.get('sleep_lora_fro_norm', 0):.4f}"
                        )
                    print(
                        f"  [{bb} SLEEP] replayed={d.get('bank_replayed')} loss={d.get('loss_start', 0):.4f}->{d.get('loss_end', 0):.4f} "
                        f"br_Δ={d.get('bridge_sleep_delta_l2', 0):.4f} pf_Δ={d.get('prefrontal_sleep_delta_l2', 0):.4f}"
                        f"{lora_s} base_diff={d.get('base_diff', 0):.1f} gen={d.get('generation')}"
                    )
                elif low == "reset":
                    r = await client.post("/reset")
                    print(f"  [RESET] {json.dumps(r.json(), ensure_ascii=False)}")
                elif low.startswith("compare "):
                    txt = cmd[8:].strip()
                    if not txt:
                        continue
                    r_live = await client.post("/interact", json={"text": txt})
                    r_base = await client.post("/compare_baseline", json={"text": txt})
                    dl, db = r_live.json(), r_base.json()
                    bb = backbone_badge(dl.get("backbone"))
                    print(
                        f"  --- LIVE [{bb}] ({dl.get('mode')}, E={dl.get('energy_E', 0):.2f}, "
                        f"tri={dl.get('trivalent_label')}, v={dl.get('v_som', 0):+.2f}, "
                        f"tau={dl.get('tau_mean', 1):.4f}, sleep_fro={dl.get('sleep_lora_fro_norm', 0):.4f}) ---"
                    )
                    if dl.get("inner"):
                        print(f"    [INNER] {dl['inner']}")
                    print(f"    [{'SPEAK' if dl.get('mode') == 'speak' else 'SILENT <|yield|>'}] {dl.get('speak', '')}")
                    print("  --- BASELINE (isolated, h_t=0) ---")
                    if db.get("inner"):
                        print(f"    [INNER] {db['inner']}")
                    print(f"    [{'SPEAK' if db.get('mode') == 'speak' else 'SILENT <|yield|>'}] {db.get('speak', '')}")
                else:
                    r = await client.post("/interact", json={"text": cmd})
                    if r.status_code != 200:
                        print(f"  [ERR {r.status_code}] {r.text}")
                        continue
                    d = r.json()
                    bb = backbone_badge(d.get("backbone"))
                    badge = d.get("trivalent_label", "¬X")
                    print(
                        f"  [{bb}] (E={d.get('energy_E', 0):.3f}  R={d.get('inquiry_ratio_R', 0):.3f}  "
                        f"tri=[{badge}]  v={d.get('v_som', 0):+.2f}  tau={d.get('tau_mean', 1):.4f}  "
                        f"sleep_fro={d.get('sleep_lora_fro_norm', 0):.4f})"
                    )
                    if d.get("inner"):
                        print(f"  [INNER] {d['inner']}")
                    if d.get("mode") == "yield":
                        print("  [SILENT <|yield|>]")
                    else:
                        print(f"  [SPEAK] {d.get('speak', '')}")
        except (EOFError, KeyboardInterrupt):
            pass
        finally:
            stop_evt.set()
            ws_task.cancel()
            try:
                await ws_task
            except asyncio.CancelledError:
                pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AUTOPOIESIS II CLI Observer")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8092)
    parser.add_argument("--show-ticks", action="store_true", help="Print 1 Hz telemetry lines continuously")
    args = parser.parse_args()

    base_url = f"http://{args.host}:{args.port}"
    ws_url = f"ws://{args.host}:{args.port}/ws/telemetry"
    return asyncio.run(interactive_loop(base_url, ws_url, show_ticks=args.show_ticks))


if __name__ == "__main__":
    raise SystemExit(main())
