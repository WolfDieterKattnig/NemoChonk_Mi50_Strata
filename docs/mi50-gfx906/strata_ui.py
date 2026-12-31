#!/usr/bin/env python3
"""NemoChonk MI50 UI: the original Strata Monitor and Chat pages, adapted to gfx906.

This is the app's own Monitor and Chat screens rebuilt for the MI50 rig. The
composition, class names, chart geometry and wording come from the real app;
only the plumbing is new, because the rig has no Tauri shell, no Node host and
no npm - it has one Python 3 and a card in a slot.

Taken from, and kept close to:
  app/host/src/screens/Monitor.tsx   - card order, Overview/Detailed split, source labels
  app/host/src/screens/Chat.tsx      - st-msg / st-bubble / composer vocabulary
  app/host/src/styles/monitor.css    - Monitor layout rules (transplanted near-verbatim)
  app/host/src/styles/kit/components.css + kit/tokens.css - design tokens and controls
  app/host/src/lib/monitor-chart.ts  - referencePaths: 100x32 spark, y=30-v/top*26, 12% area
  app/host/src/components/charts.tsx - Gauge: 270 arc, r=50, stroke 10, dasharray 235.6/314.2
  app/host/src/lib/format.ts         - tokens(), tps(), duration(), contextLabel()
  app/host/src/lib/monitor-summary.ts- the sentence under the request table
  app/host/public/icons/sprite.svg   - icons (trimmed copy: strata-ui-icons.svg)

What the app gets from its Node host, this file measures itself: amdgpu sysfs,
/proc, the engine's /health and its log lines. Where the MI50 engine cannot
answer a question the app asks, the card says so instead of guessing - the app's
own Measured / Estimated / Unavailable labels are kept for exactly that reason.

Run on the MI50 host:
    python3 strata_ui.py [--port 8124] [--host 0.0.0.0] [--engine http://127.0.0.1:8123]

Opt-in. The plain dashboard (dashboard.py) stays the default path and is not
touched by this file; run one or the other, both bind the same port.
"""
import argparse
import glob
import http.client
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HISTORY_SAMPLES = 120          # points kept for every sparkline
SAMPLE_SECONDS = 2.0           # seconds between samples (240 s of history)


def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8124)
    a.add_argument("--host", default="0.0.0.0")
    a.add_argument("--engine", default="http://127.0.0.1:8123")
    a.add_argument("--cid-file", default=os.path.expanduser("~/Strata-MI50/.server_cid"))
    a.add_argument("--log-lines", type=int, default=400)
    a.add_argument("--selftest", action="store_true",
                   help="check the page and the collectors, then exit (no port is opened)")
    return a.parse_args()


ARGS = parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
# The tested-safe ladder from docs/mi50-gfx906 README M5.5; the engine takes any
# value up to the model metadata (1M), the ceiling is VRAM.
CTX_CHOICES = (33024, 65536, 131072, 262144)

STATE = {
    "lock": threading.Lock(),
    "log": [],
    "live": None,            # the request this page itself is proxying, if any
    "hist": {},              # t, gpu, vram, junction, mem, power, cpu, disk, decode, prefill
    "energy_wh": 0.0,
    "prev": {},              # cpu stat line / disk sectors snapshots for the deltas
    "power_w": None,
    "latest": {},            # the newest sample, so one poll answers every card
}

# ---------------------------------------------------------------- sysfs -----

def rd(path):
    try:
        return open(path).read().strip()
    except Exception:
        return ""


def gpu_base():
    """The AMD card's PCI directory, whatever slot it happens to sit in.

    The rig has an RTX 3060 alongside the MI50, so the card is found by vendor
    class rather than by a fixed path.
    """
    cached = STATE["prev"].get("gpu_base")
    if cached and os.path.isdir(cached):
        return cached
    for d in sorted(glob.glob("/sys/bus/pci/devices/*")):
        if rd(d + "/vendor") == "0x1002" and rd(d + "/class").startswith("0x03"):
            STATE["prev"]["gpu_base"] = d
            return d
    return None


def hwmon_of(base):
    for h in glob.glob(base + "/hwmon/hwmon*") + glob.glob(base + "/device/hwmon/hwmon*"):
        if rd(h + "/name") == "amdgpu":
            return h
    return None


def num(path):
    v = rd(path)
    return int(v) if v.lstrip("-").isdigit() else None


def hwmon_temps(hw):
    """GPU temperatures keyed by the name the kernel gives them.

    The kernel labels its own sensors - on this card temp1 is edge, temp2 junction, temp3
    mem - and the label, not the tempN number, is what stays true across kernels. Reading
    by number is kept only as a fallback for when the label files cannot be read, and the
    result says which of the two was used, because that is a weaker claim.
    """
    out = {"edge_c": None, "junction_c": None, "mem_c": None, "temp_src": None}

    def celsius(raw):
        """amdgpu reports millidegrees (30000 is 30 C). A reading under 1000 is taken as
        already being degrees: dividing that would silently show 0 C, and the guard next
        door would then never fire, which is the worse way to be wrong."""
        if raw is None:
            return None
        return raw // 1000 if raw >= 1000 else raw

    want = {"edge": "edge_c", "junction": "junction_c", "tj": "junction_c",
            "mem": "mem_c", "memory": "mem_c", "hbm": "mem_c", "hbm2": "mem_c"}
    paths = []
    for f in glob.glob(hw + "/temp*_input"):
        name = os.path.basename(f)
        try:
            idx = int(name[4:-6])
        except ValueError:
            idx = 99
        paths.append((idx, f))
    paths.sort()
    labelled = False
    for idx, f in paths:
        label = (rd(f[:-6] + "_label") or "").strip().lower()
        key = want.get(label)
        if key and out[key] is None:
            out[key] = celsius(num(f))
            labelled = True
    if not labelled:
        for idx, f in paths:
            if idx == 1 and out["edge_c"] is None:
                out["edge_c"] = celsius(num(f))
            elif idx == 2 and out["junction_c"] is None:
                out["junction_c"] = celsius(num(f))
            elif idx == 3 and out["mem_c"] is None:
                out["mem_c"] = celsius(num(f))
    if paths:
        out["temp_src"] = "labels" if labelled else "order-fallback"
    return out


def hwmon_freqs(hw):
    """Core and HBM clock in MHz from the hwmon freq files (they report Hz).

    On this card freq1 is the graphics clock and freq2 is the HBM clock, and both agree with
    the level the driver marks with '*' in pp_dpm_sclk / pp_dpm_mclk: 923 MHz against
    "0: 925Mhz *", and 350 MHz idle against "0: 350Mhz *", rising to 800 MHz during a
    generation (the card's HBM table is 350 / 800 / 1000 MHz). The hwmon files are read
    because they answer without parsing a table.
    """
    out = {"clock_mhz": None, "mem_clock_mhz": None}
    v = num(hw + "/freq1_input")
    if v:
        out["clock_mhz"] = v // 1000000
    v = num(hw + "/freq2_input")
    if v:
        out["mem_clock_mhz"] = v // 1000000
    return out


def gpu_readings():
    base = gpu_base()
    if not base:
        return None
    hw = hwmon_of(base)
    out = {
        "id": os.path.basename(base),
        "name": rd(base + "/label") or "AMD GPU",
        "busy": num(base + "/gpu_busy_percent"),
        "vram_used": num(base + "/mem_info_vram_used"),
        "vram_total": num(base + "/mem_info_vram_total"),
        "link_speed": rd(base + "/current_link_speed") or None,
        "link_width": rd(base + "/current_link_width") or None,
        "edge_c": None, "junction_c": None, "mem_c": None, "temp_src": None,
        "power_w": None, "power_cap_w": None,
        "clock_mhz": None, "mem_clock_mhz": None, "fan_pct": None,
    }
    if hw:
        out.update(hwmon_temps(hw))
        for label, key, scale in (("power1_input", "power_w", 1000000),
                                  ("power1_cap", "power_cap_w", 1000000)):
            v = num(hw + "/" + label)
            if v is not None:
                out[key] = v // scale if scale > 1 else v
        out.update(hwmon_freqs(hw))
        if out["temp_src"] == "order-fallback" and not STATE.get("temp_warned"):
            # Named in ui.out so it can be traced: the page is then labelling sensors by
            # position, which is an assumption rather than the kernel's own word.
            STATE["temp_warned"] = True
            sys.stderr.write("strata_ui: temp*_label unreadable; falling back to tempN "
                             "order (1=edge, 2=junction, 3=mem)\n")
        fan = num(hw + "/fan1_input")
        # A passively cooled card reports 0 or nothing; the app omits the reading
        # rather than showing a fan that is not there.
        if fan:
            out["fan_pct"] = fan
    return out


def cpu_percent():
    """Utilization from two /proc/stat snapshots, the same idle-delta maths as the app."""
    try:
        parts = open("/proc/stat").readline().split()[1:]
        vals = [int(x) for x in parts]
        idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
        total = sum(vals)
    except Exception:
        return None
    prev = STATE["prev"].get("cpu")
    STATE["prev"]["cpu"] = (idle, total)
    if not prev:
        return None
    didle, dtotal = idle - prev[0], total - prev[1]
    return None if dtotal <= 0 else max(0.0, min(100.0, 100.0 * (1.0 - didle / dtotal)))


def disk_rate():
    """MB/s read and write across real block devices, from /proc/diskstats deltas."""
    try:
        rows = {}
        for line in open("/proc/diskstats"):
            f = line.split()
            name, sectors_read, sectors_written = f[2], int(f[5]), int(f[9])
            if name.startswith(("loop", "ram", "dm-")) or "." in name:
                continue
            rows[name] = (sectors_read, sectors_written)
    except Exception:
        return (None, None)
    prev = STATE["prev"].get("disk")
    now = time.time()
    STATE["prev"]["disk"] = (now, rows)
    if not prev:
        return (None, None)
    dt = now - prev[0]
    if dt <= 0:
        return (None, None)
    read = sum(max(0, r - prev[1][n][0]) for n, (r, _) in rows.items() if n in prev[1])
    write = sum(max(0, w - prev[1][n][1]) for n, (_, w) in rows.items() if n in prev[1])
    return (read * 512 / 1e6 / dt, write * 512 / 1e6 / dt)


def meminfo():
    d = {}
    try:
        for line in open("/proc/meminfo"):
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0])
    except Exception:
        pass
    return d


def cpu_temp_c():
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        v = num(z)
        if v is not None and 0 < v < 150000:
            return round(v / 1000)
    return None


def engine_pid():
    for p in glob.glob("/proc/[0-9]*"):
        try:
            cl = open(p + "/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            if "strata-nemochonk" in cl and "--port" in cl:
                return int(p.rsplit("/", 1)[-1])
        except Exception:
            pass
    return None


def engine_rss_gib():
    pid = engine_pid()
    if not pid:
        return None
    try:
        for line in open("/proc/%d/status" % pid):
            if line.startswith("VmRSS"):
                return round(int(line.split()[1]) / 1048576.0, 1)
    except Exception:
        pass
    return None


def engine_health():
    try:
        with urllib.request.urlopen(ARGS.engine.rstrip("/") + "/health", timeout=3) as r:
            return json.load(r)
    except Exception:
        return None


# ------------------------------------------------------- engine request log --

REQ_RE = re.compile(
    r"#(?P<n>\d+)\s+(?P<mode>JSON|SSE)\s+pp=(?P<pp_n>\d+)\s+\((?P<pp_s>[\d.]+)\s+tok/s\)\s+"
    r"tg=(?P<tg_n>\d+)\s+\((?P<tg_s>[\d.]+)\s+tok/s\)\s+hit=(?P<hit>[\d.]+)%\s+"
    r"mtp=(?P<mtp>[\d.]+)%\s+finish=(?P<finish>\w+)")
TS_RE = re.compile(r"^(?P<t>\d{4}-\d{2}-\d{2}T[\d:.]+Z?)\s")


def refresh_request_log():
    """The engine writes one line per completed request; docker logs gives them to us.

    `-t` asks docker for the container timestamp so the request table can carry a
    Time column, the same column the app's Monitor has.
    """
    cid = rd(ARGS.cid_file)
    if not cid:
        return
    cmd = ["docker", "logs", "-t", "--tail", str(ARGS.log_lines), cid]
    pw = os.path.expanduser("~/.sudo_pw")
    if os.path.exists(pw):
        cmd = ["sudo", "-S"] + cmd
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           input=open(pw).read() if os.path.exists(pw) else "")
        logs = (r.stdout or "") + (r.stderr or "")
    except Exception:
        return
    out = []
    for line in logs.splitlines():
        m = REQ_RE.search(line)
        if not m:
            continue
        g = m.groupdict()
        ts = TS_RE.match(line.strip())
        pp_s, tg_s, tg_n = float(g["pp_s"]), float(g["tg_s"]), int(g["tg_n"])
        # Duration is not in the log line; prompt tokens / prompt speed plus
        # generated tokens / decode speed is what the line does give. Marked
        # "Estimated" in the table header for that reason.
        dur = (int(g["pp_n"]) / pp_s * 1000 if pp_s > 0 else 0) + (tg_n / tg_s * 1000 if tg_s > 0 else 0)
        out.append({
            "n": int(g["n"]), "mode": g["mode"],
            "at": ts.group("t") if ts else None,
            "pp_n": int(g["pp_n"]), "pp_s": pp_s, "tg_n": tg_n, "tg_s": tg_s,
            "hit": float(g["hit"]), "mtp": float(g["mtp"]), "finish": g["finish"],
            "dur_ms": round(dur),
        })
    with STATE["lock"]:
        # docker's timestamp is container time (UTC); comparing it with local
        # time would put every request in the wrong window. A request we have
        # not seen before is stamped with the moment we saw it instead.
        seen = {r["n"]: r.get("observed") for r in STATE["log"]}
        max_n = max([r["n"] for r in STATE["log"]], default=0)
        now = time.time()
        for r in out:
            r["observed"] = seen.get(r["n"]) or (now if r["n"] > max_n else None)
        STATE["log"] = out[-60:]


def sample():
    """One sample of everything: into the history ring, and as the latest reading."""
    gpu, cpu = gpu_readings(), cpu_percent()
    rd_mbs, wr_mbs = disk_rate()
    mi = meminfo()
    now = time.time()
    with STATE["lock"]:
        h = STATE["hist"]
        if STATE["power_w"] is not None:
            STATE["energy_wh"] += STATE["power_w"] * SAMPLE_SECONDS / 3600.0
        STATE["power_w"] = gpu.get("power_w") if gpu else None
        pairs = {
            "t": now,
            "gpu": gpu.get("busy") if gpu else None,
            "vram": (gpu["vram_used"] / 2**30) if gpu and gpu["vram_used"] is not None else None,
            "junction": gpu.get("junction_c") if gpu else None,
            "mem": gpu.get("mem_c") if gpu else None,
            "power": gpu.get("power_w") if gpu else None,
            "cpu": cpu,
            "disk": rd_mbs,
            "decode": None, "prefill": None,
        }
        last = STATE["log"][-1] if STATE["log"] else None
        if last and last.get("observed") and now - last["observed"] < 20:
            pairs["decode"], pairs["prefill"] = last["tg_s"], last["pp_s"]
        for k, v in pairs.items():
            h.setdefault(k, []).append(v)
            if len(h[k]) > HISTORY_SAMPLES:
                del h[k][0]
        STATE["latest"] = {
            "sys": gpu, "cpu_pct": cpu,
            "disk": {"read_mbs": rd_mbs, "write_mbs": wr_mbs},
            "rss_gib": engine_rss_gib(), "cpu_temp_c": cpu_temp_c(),
            "host": ({"used_gib": round((mi["MemTotal"] - mi["MemAvailable"]) / 1048576.0, 0),
                      "total_gib": round(mi["MemTotal"] / 1048576.0, 0)} if mi else
                     {"used_gib": None, "total_gib": None}),
        }
        # The engine answers /health from the same single thread that is busy generating,
        # so a poll during a request times out. That is the card working, not dying: keep
        # the last good answer for a short while and say how old it is, instead of
        # blanking the cards and calling an engine that is mid-request "offline".
        health = engine_health()
        if health:
            STATE["engine_last"] = {"info": health, "at": now}
        cached = STATE.get("engine_last")
        if health:
            STATE["latest"]["engine"], STATE["latest"]["engine_fresh"] = health, True
            STATE["latest"]["engine_age"] = 0
        elif cached and now - cached["at"] < 60:
            STATE["latest"]["engine"], STATE["latest"]["engine_fresh"] = cached["info"], False
            STATE["latest"]["engine_age"] = round(now - cached["at"])
        else:
            STATE["latest"]["engine"], STATE["latest"]["engine_fresh"] = None, False
            STATE["latest"]["engine_age"] = None


def poller():
    while True:
        try:
            sample()
        except Exception:
            pass
        time.sleep(SAMPLE_SECONDS)


def log_refresher():
    while True:
        try:
            refresh_request_log()
        except Exception:
            pass
        time.sleep(2.0)


def stats():
    """Everything the page asks for, in one JSON - all readings come from the sampler,
    so two browsers polling at once cannot make the engine answer the same question
    twice in a second."""
    with STATE["lock"]:
        requests = list(STATE["log"])
        live = dict(STATE["live"]) if STATE["live"] else None
        hist = {k: list(v) for k, v in STATE["hist"].items()}
        energy = STATE["energy_wh"]
        latest = dict(STATE["latest"])
    totals = {"requests": len(requests)}
    if requests:
        totals.update(
            tokens_out=sum(r["tg_n"] for r in requests),
            prompt=sum(r["pp_n"] for r in requests),
            tg_s=round(sum(r["tg_s"] for r in requests) / len(requests), 1),
            pp_s=round(sum(r["pp_s"] for r in requests) / len(requests), 1),
            hit=round(sum(r["hit"] for r in requests) / len(requests), 1),
            mtp=round(sum(r["mtp"] for r in requests) / len(requests), 1),
        )
    return {
        "t": time.time(),
        "sys": latest.get("sys"),
        "cpu_pct": latest.get("cpu_pct"),
        "load1": round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None,
        "cpu_temp_c": latest.get("cpu_temp_c"),
        "disk": latest.get("disk") or {"read_mbs": None, "write_mbs": None},
        "rss_gib": latest.get("rss_gib"),
        "host": latest.get("host") or {"used_gib": None, "total_gib": None},
        "engine": latest.get("engine"),
        "engine_fresh": latest.get("engine_fresh", False),
        "engine_age": latest.get("engine_age"),
        "requests": requests,
        "live": live,
        "totals": totals,
        "history": hist,
        "energy_wh": round(energy, 1),
        "ctx_choices": list(CTX_CHOICES),
    }


# ------------------------------------------------------------------- page ---
# One raw string: no Python interpolation anywhere in it, so a "\n" written in
# the JavaScript stays JavaScript. The plain dashboard once shipped a page whose
# script died on an escaped newline; this keeps the two languages apart.
# Sentinels around the CSS and the script let --selftest extract and check them.

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="dark light">
<title>NemoChonk MI50 · Monitor</title>
<!--UI-CSS-START-->
<style>
/* Design tokens copied from app/host/src/styles/kit/tokens.css (light and dark).
   The rig runs the page dark; a light preference flips the same values. */
:root{
  --st-font:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --st-font-mono:ui-monospace,"SF Mono","Cascadia Code",Consolas,monospace;
  --st-fs-xs:12px; --st-fs-sm:13px; --st-fs-md:14px; --st-fs-base:16px; --st-fs-lg:18px;
  --st-fs-stat:32px;
  --st-s-1:4px; --st-s-2:8px; --st-s-3:12px; --st-s-4:16px; --st-s-5:20px; --st-s-6:24px; --st-s-8:32px;
  --st-r-sm:8px; --st-r-md:14px; --st-r-lg:20px; --st-r-pill:9999px;
  --st-ease:cubic-bezier(.2,.7,.2,1); --st-dur:160ms;
  --st-surface:#141b23; --st-surface-2:#1d2226; --st-bg:#070a0e;
  --st-line:#273240; --st-line-soft:#1d2633;
  --st-ink:#f1f5f9; --st-ink-soft:#cfd8e3; --st-ink-muted:#8e9cb0; --st-icon:#b8c5d6;
  --st-accent:#34d399; --st-accent-hover:#4ade80; --st-accent-ink:#052e20;
  --st-accent-tint:rgba(52,211,153,.12); --st-accent-text:#6ee7b7;
  --st-info:#3aa9ff; --st-info-tint:rgba(58,169,255,.12); --st-info-text:#7cc4ff;
  --st-warn:#f5b53d; --st-warn-tint:rgba(245,181,61,.12); --st-warn-text:#f8c96a;
  --st-danger:#ff5a6e; --st-danger-tint:rgba(255,90,110,.12); --st-danger-text:#ff8a98;
  --st-focus:#7b93ff; --st-hairline:rgba(39,50,64,.7);
  --st-sh-card:0 1px 2px rgba(0,0,0,.4); --st-sh-bar:0 12px 32px rgba(0,0,0,.45),0 2px 6px rgba(0,0,0,.35);
  --st-measure:56ch;
}
@media (prefers-color-scheme: light){
  :root{
    --st-surface:#f7f9fc; --st-surface-2:#f7f7f7; --st-bg:#e5ebf2;
    --st-line:#d0dbe7; --st-line-soft:#dde5ef;
    --st-ink:#0f172a; --st-ink-soft:#243042; --st-ink-muted:#4c5a6c; --st-icon:#4c5a6c;
    --st-accent:#10b981; --st-accent-hover:#0c8a60; --st-accent-ink:#ffffff;
    --st-accent-tint:#ecfdf5; --st-accent-text:#0a7a55;
    --st-info:#0f97ff; --st-info-tint:#e8f4ff; --st-info-text:#0668c2;
    --st-warn:#e39b0b; --st-warn-tint:#fff6e0; --st-warn-text:#8a5a00;
    --st-danger:#e0283f; --st-danger-tint:#fdecee; --st-danger-text:#b01a2e;
    --st-focus:#405de6; --st-hairline:rgba(208,219,231,.7);
    --st-sh-card:0 18px 7px rgba(0,0,0,.01),0 10px 6px rgba(0,0,0,.02),0 4px 4px rgba(0,0,0,.03),0 1px 2px rgba(0,0,0,.04);
    --st-sh-bar:0 54px 21px rgba(0,0,0,.01),0 30px 18px rgba(0,0,0,.03),0 13px 13px rgba(0,0,0,.05),0 3px 7px rgba(0,0,0,.06);
  }
}
*{box-sizing:border-box}
body{margin:0;background:var(--st-bg);color:var(--st-ink);font:400 var(--st-fs-md)/1.5 var(--st-font)}
/* A class that sets display (the chat column does) wins over the hidden attribute,
   which is how the chat composer ended up under the Monitor. */
[hidden]{display:none !important}
.st-icon{width:18px;height:18px;flex:none;color:var(--st-icon)}
.muted{color:var(--st-ink-muted)} .xs{font-size:var(--st-fs-xs)} .num{font-variant-numeric:tabular-nums}
.small{font-size:var(--st-fs-sm)}
/* kit/components.css */
.st-card{background:var(--st-surface);border:1px solid var(--st-line);border-radius:var(--st-r-lg);box-shadow:var(--st-sh-card);padding:var(--st-s-5);min-width:0}
.st-metric__label{display:flex;align-items:center;gap:8px;font-size:var(--st-fs-sm);font-weight:500;color:var(--st-ink-muted)}
.st-metric__value{font-weight:900;font-size:var(--st-fs-stat);line-height:1;letter-spacing:-.01em;font-variant-numeric:tabular-nums}
.st-metric__unit{font-weight:500;font-size:var(--st-fs-md);color:var(--st-ink-muted);margin-left:4px}
.st-progress{height:8px;border-radius:var(--st-r-pill);background:var(--st-surface-2);border:1px solid var(--st-line-soft);overflow:hidden}
.st-progress__bar{height:100%;border-radius:inherit;background:var(--st-accent);transition:width var(--st-dur) var(--st-ease)}
.st-progress[data-tone="info"] .st-progress__bar{background:var(--st-info)}
.st-progress[data-tone="warn"] .st-progress__bar{background:var(--st-warn)}
.st-progress[data-tone="danger"] .st-progress__bar{background:var(--st-danger)}
.st-gauge{position:relative;width:150px;height:150px}
.st-gauge__track{stroke:var(--st-surface-2)} .gauge__readout{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px}
.st-table{width:100%;border-collapse:collapse;font-size:var(--st-fs-md);font-variant-numeric:tabular-nums}
.st-table th{text-align:left;font-weight:500;font-size:var(--st-fs-xs);letter-spacing:.04em;text-transform:uppercase;color:var(--st-ink-muted);padding:10px 12px;border-bottom:1px solid var(--st-line)}
.st-table td{padding:12px;border-bottom:1px solid var(--st-line-soft);color:var(--st-ink-soft)}
.st-table tr:hover td{background:var(--st-surface-2)} .st-table .num{text-align:right}
.st-badge{display:inline-flex;align-items:center;gap:6px;height:24px;padding:0 10px;border-radius:var(--st-r-pill);font-size:var(--st-fs-xs);font-weight:700;background:var(--st-surface-2);color:var(--st-ink-muted);border:1px solid var(--st-line)}
.st-badge::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor}
.st-badge[data-phase="reading"]{background:var(--st-info-tint);color:var(--st-info-text);border-color:transparent}
.st-badge[data-phase="generating"],.st-badge[data-phase="idle"][data-active="true"]{background:var(--st-accent-tint);color:var(--st-accent-text);border-color:transparent}
.st-badge[data-phase="queued"]{background:var(--st-warn-tint);color:var(--st-warn-text);border-color:transparent}
.st-badge[data-phase="error"]{background:var(--st-danger-tint);color:var(--st-danger-text);border-color:transparent}
.st-btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;height:42px;padding:0 18px;border-radius:var(--st-r-md);border:0;font:700 var(--st-fs-md)/1 var(--st-font);cursor:pointer;transition:background var(--st-dur),transform 120ms}
.st-btn:active{transform:translateY(1px)}
.st-btn--primary{background:var(--st-accent);color:var(--st-accent-ink)}
.st-btn--primary:hover{background:var(--st-accent-hover)}
.st-btn--secondary{background:transparent;color:var(--st-ink);border:1.5px solid var(--st-line)}
.st-btn--secondary:hover{background:var(--st-surface-2)}
.st-btn--sm{height:32px;padding:0 12px;font-size:var(--st-fs-xs)}
.st-btn--icon{width:36px;height:36px;padding:0;border-radius:10px;background:transparent;color:var(--st-ink-muted)}
.st-btn--icon:hover{background:var(--st-surface-2);color:var(--st-ink)}
.st-btn:disabled{opacity:.45;cursor:not-allowed}
.st-input,select.st-input{height:36px;padding:0 12px;border-radius:var(--st-r-md);border:1.5px solid var(--st-line);background:var(--st-surface);color:var(--st-ink);font:400 var(--st-fs-sm) var(--st-font)}
.h4{font-size:var(--st-fs-lg);font-weight:700;margin:0}
.stack{display:flex;flex-direction:column;gap:var(--st-s-6)}
.section-toolbar{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}
.seg{display:inline-flex;border:1px solid var(--st-line);border-radius:var(--st-r-pill);padding:3px;background:var(--st-surface)}
.seg button{border:0;background:transparent;color:var(--st-ink-muted);height:28px;padding:0 14px;border-radius:var(--st-r-pill);font:700 var(--st-fs-xs) var(--st-font);cursor:pointer}
.seg button[aria-selected="true"]{background:var(--st-accent);color:var(--st-accent-ink)}
.inline-error{color:var(--st-danger-text);font-size:var(--st-fs-sm)}

/* header: the app has a nav rail; a standalone page carries the two screens as tabs */
.shell{max-width:1160px;margin:0 auto;padding:0 var(--st-s-5)}
.top{position:sticky;top:0;z-index:5;background:color-mix(in srgb,var(--st-bg) 88%,transparent);
  border-bottom:1px solid var(--st-line);backdrop-filter:blur(12px)}
.top__inner{display:flex;align-items:center;gap:var(--st-s-4);flex-wrap:wrap;padding:10px 0}
.brand{display:flex;align-items:baseline;gap:10px;min-width:0}
.brand b{font-size:var(--st-fs-lg);font-weight:800;letter-spacing:-.01em}
.brand span{font-size:var(--st-fs-xs);color:var(--st-ink-muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tabs{display:flex;gap:6px}
.tabs button{display:inline-flex;align-items:center;gap:8px;height:36px;padding:0 16px;border-radius:var(--st-r-pill);
  border:1px solid transparent;background:transparent;color:var(--st-ink-muted);font:700 var(--st-fs-sm) var(--st-font);cursor:pointer}
.tabs button[aria-selected="true"]{background:var(--st-surface);border-color:var(--st-line);color:var(--st-ink)}
.top__right{margin-left:auto;display:flex;align-items:center;gap:var(--st-s-2);flex-wrap:wrap}
.engine-state{font-size:var(--st-fs-xs);color:var(--st-ink-muted);max-width:34ch}
.engine-state[data-state="busy"]{color:var(--st-warn-text)}

/* app/host/src/styles/monitor.css, transplanted */
.monitor-dashboard{--st-chart-decode:var(--st-accent);--st-chart-prefill:color-mix(in srgb,var(--st-accent) 65%,black);padding:0}
.monitor-state{display:flex;flex-direction:column;gap:14px}
.monitor-state__head{display:flex;align-items:center;flex-wrap:wrap;gap:12px 18px}
.monitor-state h2,.monitor-context h2,.monitor-requests h2{margin:0}
.monitor-state__badges{display:flex;flex-wrap:wrap;gap:7px}
.monitor-state__badges .st-badge{opacity:.38;transition:opacity var(--st-dur)}
.monitor-state__badges .st-badge[data-active="true"]{opacity:1}
.monitor-state__reading{display:flex;justify-content:space-between;flex-wrap:wrap;gap:6px 18px}
.monitor-device-selectors{margin-left:auto;display:flex;flex-wrap:wrap;gap:8px;max-width:100%;align-items:center}
.monitor-metrics{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px}
.monitor-metric{min-width:0;min-height:172px;padding:18px 20px;display:flex;flex-direction:column;gap:16px}
.monitor-metric .st-metric__label{flex-wrap:wrap;gap:6px;font-size:12px}
.monitor-metric__source{margin-left:auto;color:var(--st-ink-muted);font-size:var(--st-fs-xs);font-weight:400}
.monitor-metric .st-metric__value{font-size:clamp(22px,2.3vw,32px);overflow-wrap:anywhere}
.monitor-metric .st-metric__unit{font-size:12px;white-space:nowrap}
.monitor-metric__sub{margin-top:10px;min-height:16px;line-height:1.45;overflow-wrap:anywhere}
.monitor-speed-values{display:flex;justify-content:space-between;gap:10px}
.monitor-speed-values>div{min-width:0}
.monitor-speed-values>div:last-child{text-align:right}
.monitor-speed-values .st-metric__value{font-size:clamp(20px,2vw,28px)}
.monitor-metric__reading{display:flex;flex-wrap:wrap;align-items:flex-end;gap:12px;min-width:0}
.monitor-spark{margin-top:auto;height:32px;flex:none;position:relative}
.monitor-spark>svg{display:block;width:100%;height:32px;overflow:visible}
.monitor-spark:focus-visible{outline:1px solid var(--st-ink-muted);outline-offset:4px;border-radius:4px}
.monitor-spark .spark__readout{position:absolute;z-index:2;top:-28px;max-width:max(100%,260px);font-size:11px;white-space:normal;
  background:var(--st-surface);border:1px solid var(--st-line);border-radius:var(--st-r-sm);padding:3px 7px}
.monitor-spark .spark__ago{color:var(--st-ink-muted)}
.monitor-context-requests{display:grid;grid-template-columns:minmax(250px,1fr) minmax(0,2.4fr);gap:16px;align-items:stretch}
.monitor-context{display:flex;flex-direction:column;gap:8px}
.monitor-context__gauge{align-self:center;margin:10px auto 16px}
.monitor-bar-reading{display:flex;justify-content:space-between;gap:12px;font-size:12px;margin-top:8px}
.monitor-bar-reading>span:last-child{text-align:right}
.monitor-requests{min-width:0;display:flex;flex-direction:column;gap:14px}
.monitor-request-table{overflow:auto;border:0;border-radius:0;box-shadow:none;background:transparent}
.monitor-request-table[data-expanded="true"]{max-height:420px}
.monitor-request-table .st-table{min-width:700px;font-size:12px}
.monitor-request-table .st-table th{font-size:10px;font-weight:500;letter-spacing:.03em;white-space:nowrap;padding:10px 8px}
.monitor-request-table .st-table td{padding:12px 8px;white-space:nowrap}
.request-status{display:inline-flex;align-items:center;gap:6px;font-size:var(--st-fs-xs);font-weight:700}
.request-status[data-state="done"]{color:var(--st-accent-text)}
.request-status[data-state="length"]{color:var(--st-warn-text)}
.request-status[data-state="error"]{color:var(--st-danger-text)}
.monitor-request-totals{margin:auto 0 0;padding-top:10px}
.monitor-scope-note{margin:0}
.monitor-readings{padding:12px 20px}
.monitor-readings dl{margin:0;display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px 24px}
.monitor-readings dl>div{display:flex;flex-direction:column;gap:2px;min-width:0}
.monitor-readings dt{color:var(--st-ink-muted);font-size:12px}
.monitor-readings dd{margin:0;font-size:15px;font-weight:600;overflow-wrap:anywhere}

/* Chat: app/host/src/screens/Chat.tsx uses st-msg / st-bubble / composer */
.chat{display:flex;flex-direction:column;gap:var(--st-s-4);min-height:calc(100vh - 190px)}
.chatcol{flex:1;display:flex;flex-direction:column;gap:var(--st-s-4);overflow-y:auto;padding:var(--st-s-2) 0}
.st-msg{display:flex;flex-direction:column;gap:6px;max-width:720px}
.st-msg--user{align-self:flex-end;align-items:flex-end}
.st-bubble{padding:12px 16px;border-radius:var(--st-r-lg);font-size:var(--st-fs-base);line-height:1.55;color:var(--st-ink-soft);white-space:pre-wrap;overflow-wrap:anywhere}
.st-msg--user .st-bubble{background:var(--st-accent);color:var(--st-accent-ink);border-bottom-right-radius:6px}
.st-msg--assistant .st-bubble{background:var(--st-surface);border:1px solid var(--st-line);border-bottom-left-radius:6px}
.st-bubble code{font:400 var(--st-fs-sm)/1.5 var(--st-font-mono);background:var(--st-surface-2);padding:1px 5px;border-radius:5px}
.st-bubble pre{margin:8px 0;padding:12px;background:var(--st-surface-2);border:1px solid var(--st-line-soft);border-radius:var(--st-r-sm);overflow-x:auto}
.st-bubble pre code{background:transparent;padding:0}
.st-bubble img{max-width:min(420px,100%);border-radius:var(--st-r-sm);border:1px solid var(--st-line);display:block;margin:6px 0}
.st-msg__meta{font-size:var(--st-fs-xs);color:var(--st-ink-muted);display:flex;gap:8px;align-items:center}
.st-msg__actions{display:flex;gap:4px}
.typing i{display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--st-ink-muted);margin-right:3px;animation:blink 1.2s infinite}
@keyframes blink{0%,80%,100%{opacity:.25}40%{opacity:1}}
.composerwrap{position:sticky;bottom:0;padding-bottom:var(--st-s-3)}
.composer .st-composer{display:flex;flex-direction:column;gap:8px;padding:10px;background:color-mix(in srgb,var(--st-surface) 92%,transparent);
  border:1px solid var(--st-line);border-radius:var(--st-r-lg);box-shadow:var(--st-sh-bar)}
.composer .st-composer:focus-within{border-color:color-mix(in srgb,var(--st-accent) 45%,var(--st-line))}
.st-composer textarea{border:0;outline:0;resize:none;background:transparent;color:var(--st-ink);font:400 var(--st-fs-base)/1.5 var(--st-font);padding:6px 8px;min-height:56px;width:100%}
.st-composer__bar{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.st-composer__bar .spacer{flex:1}
.composer-attachments{display:flex;gap:8px;flex-wrap:wrap}
.composer-attachments .chip{display:inline-flex;align-items:center;gap:8px;font-size:var(--st-fs-xs);
  border:1px solid var(--st-line);border-radius:var(--st-r-pill);padding:4px 10px;color:var(--st-ink-muted)}
.composer__hint{font-size:var(--st-fs-xs);color:var(--st-ink-muted);margin:6px 2px 0}
@media (max-width:1100px){.monitor-metric{padding:16px}.monitor-metric__source{flex-basis:100%;margin:0}}
@media (max-width:950px){.monitor-context-requests{grid-template-columns:1fr}}
@media (max-width:767px){.monitor-metrics{grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
  .monitor-request-table .st-table{min-width:620px}.top__right{margin-left:0;width:100%}}
@media (max-width:480px){.monitor-metric{padding:12px;min-height:182px;gap:12px}
  .monitor-metric .st-metric__label{font-size:11px}.monitor-metric .st-metric__value{font-size:22px}}
</style>
<!--UI-CSS-END-->
</head><body>
<header class="top"><div class="shell top__inner">
  <div class="brand"><b>NemoChonk Nano-95B</b><span id=dev>MI50</span></div>
  <div class="tabs" role=tablist aria-label="Screen">
    <button id=tab-monitor role=tab aria-selected=true onclick="tab('monitor')"><svg class=st-icon viewBox="0 0 24 24" fill="none"><use href="/icons/sprite.svg#i-activity"/></svg>Monitor</button>
    <button id=tab-chat role=tab aria-selected=false onclick="tab('chat')"><svg class=st-icon viewBox="0 0 24 24" fill="none"><use href="/icons/sprite.svg#i-chat"/></svg>Chat</button>
  </div>
  <div class="top__right">
    <span id=engine class="engine-state"></span>
    <div class="seg" id=viewseg role=radiogroup aria-label="Monitor view" style="display:none">
      <button data-view=overview aria-selected=true onclick="setView('overview')">Overview</button>
      <button data-view=detailed aria-selected=false onclick="setView('detailed')">Detailed</button>
    </div>
    <select id=ctxsel class="st-input" aria-label="Context window"></select>
    <button class="st-btn st-btn--secondary st-btn--sm" onclick="applyCtx()">Apply</button>
  </div>
</div></header>
<main class="shell">
  <div id=monitor class="stack monitor-dashboard"></div>
  <div id=chat class="chat" hidden>
    <div id=chatcol class="chatcol"></div>
    <div class="composerwrap composer">
      <div class="st-composer">
        <div id=attach class="composer-attachments" hidden></div>
        <textarea id=q placeholder="Ask NemoChonk..."></textarea>
        <div class="st-composer__bar">
          <input type=file id=img accept="image/*" style="display:none">
          <button class="st-btn st-btn--icon" title="Attach an image" onclick="document.getElementById('img').click()">
            <svg class=st-icon viewBox="0 0 24 24" fill="none"><use href="/icons/sprite.svg#i-attach"/></svg></button>
          <label class=xs for=maxtok title="max tokens: a reply stops here and the engine answers finish=length; raise it for longer texts">max tokens</label>
          <select id=maxtok class="st-input"><option>256</option><option>512</option><option>1024</option><option selected>2048</option><option>4096</option><option>8192</option><option>16384</option></select>
          <label class=xs for=temp>temp</label>
          <select id=temp class="st-input"><option value=0 selected>0</option><option value=0.3>0.3</option><option value=0.7>0.7</option><option value=1>1</option></select>
          <span class=spacer></span>
          <button class="st-btn st-btn--secondary st-btn--sm" id=clear onclick="clearChat()">New chat</button>
          <button class="st-btn st-btn--primary" id=send onclick="send()">
            <svg class=st-icon viewBox="0 0 24 24" fill="none" style="color:currentColor"><use href="/icons/sprite.svg#i-send"/></svg>Send</button>
          <button class="st-btn st-btn--secondary" id=stop onclick="stop()" hidden>
            <svg class=st-icon viewBox="0 0 24 24" fill="none"><use href="/icons/sprite.svg#i-stop"/></svg>Stop</button>
        </div>
      </div>
      <p class="composer__hint">Ctrl+Enter sends. A photo takes about a minute to encode, and the engine does not answer
        during it &mdash; that is the card working, not a hang.</p>
    </div>
  </div>
</main>
<!--UI-JS-START-->
<script>
'use strict';
const $=(s)=>document.querySelector(s);
const MON=()=>$('#monitor'), CHAT=()=>$('#chatcol');
let VIEW=localStorage.getItem('mi50.view')||'overview';
let TAB=localStorage.getItem('mi50.tab')||'monitor';
let LAST=null;

/* lib/format.ts: tokens(), tps(), duration(), contextLabel(). A dash, never a zero,
   for anything the engine has not reported. */
const has=(v)=>typeof v==='number'&&isFinite(v);
const num=(v,d=0)=>has(v)?v.toLocaleString(undefined,{maximumFractionDigits:d,minimumFractionDigits:d}):'\u2014';
const tokens=(n)=>!has(n)?'\u2014':n>=1e6?(n/1e6).toFixed(1)+'M':n>=1e4?Math.round(n/1e3)+'k':n>=1e3?(n/1e3).toFixed(1)+'k':String(Math.round(n));
const tps=(v)=>!has(v)?'\u2014':v>=1000?num(Math.round(v)):v.toFixed(1);
const ctxLabel=(n)=>!has(n)?'\u2014':n>=1024?Math.round(n/1024)+'K':String(n);
const dur=(ms)=>!has(ms)?'\u2014':ms<1000?Math.round(ms)+' ms':ms<60000?(ms/1000).toFixed(1)+' s':Math.floor(Math.round(ms/1000)/60)+'m '+(Math.round(ms/1000)%60)+'s';
const pct=(u,t)=>has(u)&&has(t)&&t>0?Math.max(0,Math.min(100,u/t*100)):null;
const src=(s)=>({sensor:'Measured',engine:'Measured',reported:'Measured',estimated:'Estimated',demo:'Illustrative'}[s]||'Unavailable');
const esc=(s)=>String(s).replace(/[&<>"']/g,(c)=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const icon=(n)=>'<svg class=st-icon viewBox="0 0 24 24" fill="none"><use href="/icons/sprite.svg#i-'+n+'"/></svg>';

/* lib/monitor-chart.ts referencePaths: 100x32, y=30-value/top*26, area to y=32.
   Gaps break the line into segments rather than drawing across them. */
function referencePaths(data,maximum){
  const top=Math.max(maximum||0,...data.filter(has),1e-9);
  const pts=data.map((v,i)=>has(v)?[data.length>1?i/(data.length-1)*100:0,30-v/top*26]:null);
  const segs=[];
  for(const p of pts){ if(!p){ if(segs.length&&segs[segs.length-1].length)segs.push([]); continue; }
    if(!segs.length)segs.push([]); segs[segs.length-1].push(p); }
  const paths=segs.filter(s=>s.length>1).map(s=>{
    const line=s.map((p,i)=>(i?'L':'M')+p[0].toFixed(2)+','+p[1].toFixed(2)).join('');
    return {line:line,area:line+'L'+s[s.length-1][0].toFixed(2)+',32L'+s[0][0].toFixed(2)+',32Z'};});
  return {points:pts,paths:paths,top:top};
}
function svgSpark(data,tones,maximum,secondary){
  const primary=referencePaths(data,maximum), other=secondary?referencePaths(secondary.data):null;
  const draw=(paths,tone)=>paths.map((p)=>'<g style="color:'+tone+'"><path d="'+p.area+'" fill="currentColor" opacity=".12"/>'
    +'<path d="'+p.line+'" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/></g>').join('');
  const empty=!data.some(has)&&!(secondary&&secondary.data.some(has));
  let svg='<svg viewBox="0 0 100 32" preserveAspectRatio="none" role="img">';
  if(empty)svg+='<path d="M0,28 L100,28" fill="none" stroke="var(--st-line)" stroke-dasharray="3 3" stroke-width="1" vector-effect="non-scaling-stroke"/>';
  svg+=draw(primary.paths,tones);
  if(other&&secondary)svg+=draw(other.paths,secondary.tone);
  return svg+'</svg>';
}
function spark(label,data,unit,opts){
  opts=opts||{};
  const ts=opts.timestamps||[];
  const span=ts.length>1?Math.round((ts[ts.length-1]-ts[0])):0;
  const el=document.createElement('div');
  el.className='spark monitor-spark'; if(data.length>1)el.tabIndex=0;
  el.setAttribute('role','group'); el.setAttribute('aria-label',label+', last '+span+' seconds. Use arrow keys to inspect samples.');
  el.innerHTML=svgSpark(data,opts.tone||'var(--st-accent)',opts.maximum,opts.secondary);
  el.addEventListener('mousemove',(e)=>{const r=el.getBoundingClientRect();
    if(r.width&&data.length)show(Math.round(Math.max(0,Math.min(1,(e.clientX-r.left)/r.width))*(data.length-1)));});
  el.addEventListener('mouseleave',()=>{const x=el.querySelector('.spark__readout');if(x)x.remove()});
  el.addEventListener('focus',()=>show(data.length-1));
  el.addEventListener('blur',()=>{const x=el.querySelector('.spark__readout');if(x)x.remove()});
  function show(i){
    if(i==null||!has(data[i]))return;
    const old=el.querySelector('.spark__readout'); if(old)old.remove();
    const ago=ts.length?Math.max(0,Math.round((ts[ts.length-1]-ts[i]))):0;
    let text=num(data[i],1)+' '+unit;
    if(opts.secondary&&has(opts.secondary.data[i]))text+=', '+opts.secondary.label+' '+num(opts.secondary.data[i],1)+' '+unit;
    const readout=document.createElement('span');
    readout.className='spark__readout num'; readout.setAttribute('role','status');
    readout.textContent=text+' \u00b7 '+(ago?ago+'s ago':'now');
    readout.style.left=Math.max(0,Math.min(100-(240/el.clientWidth)*100,i/(data.length-1)*100))+'%';
    el.appendChild(readout);
  }
  return el;
}
/* components/charts.tsx Gauge: 270 degrees of r=50 (235.6 of 314.2), stroke 10, rotated 135. */
const ARC=235.6, CIRC=314.2;
function gauge(value,label,sub){
  const c=Math.max(0,Math.min(100,value||0)), dash=ARC*c/100;
  const el=document.createElement('div'); el.className='st-gauge';
  el.innerHTML='<svg viewBox="0 0 120 120" width="150" height="150" role="img" aria-label="'+esc(label)+'">'
    +'<circle class="st-gauge__track" cx="60" cy="60" r="50" fill="none" stroke-width="10" stroke-linecap="round" stroke-dasharray="'+ARC+' '+CIRC+'" transform="rotate(135 60 60)"/>'
    +'<circle cx="60" cy="60" r="50" fill="none" stroke="var(--st-accent)" stroke-width="10" stroke-linecap="round" stroke-dasharray="'+dash+' '+CIRC+'" transform="rotate(135 60 60)" style="opacity:'+(dash>=3?1:0)+'"/></svg>'
    +'<div class=gauge__readout><span style="font-size:30px;font-weight:900;line-height:1;font-variant-numeric:tabular-nums">'+esc(label)+'</span>'
    +'<span style="font-size:12px;font-weight:500;color:var(--st-ink-muted)">'+esc(sub||'')+'</span></div>';
  return el;
}
const bar=(value,tone)=>'<div class="st-progress" data-tone="'+(tone||'accent')+'" role="img"><div class="st-progress__bar" style="width:'+Math.max(0,Math.min(100,value||0))+'%"></div></div>';

function metricCard(o){
  const sec=document.createElement('section'); sec.className='st-card monitor-metric'; sec.setAttribute('aria-label',o.label);
  const head=document.createElement('div'); head.className='st-metric__label';
  if(o.hint)head.title=o.hint;
  head.innerHTML=icon(o.icon)+esc(o.label)+'<span class="monitor-metric__source xs">'+esc(src(o.source))+'</span>';
  const body=document.createElement('div');
  body.className=o.secondary?'monitor-speed-values':'monitor-metric__reading';
  const v=document.createElement('div');
  v.innerHTML='<div class="st-metric__value">'+esc(o.value)+(o.unit?'<span class="st-metric__unit">'+esc(' '+o.unit)+'</span>':'')+'</div>'
    +'<div class="monitor-metric__sub xs muted">'+esc(o.sub)+'</div>';
  body.appendChild(v);
  if(o.secondary){const s=document.createElement('div');
    s.innerHTML='<div class="st-metric__value">'+esc(o.secondary.value)+(o.secondary.unit?'<span class="st-metric__unit">'+esc(' '+o.secondary.unit)+'</span>':'')+'</div>'
      +'<div class="monitor-metric__sub xs muted">'+esc(o.secondary.sub)+'</div>'; body.appendChild(s);}
  sec.appendChild(head); sec.appendChild(body);
  sec.appendChild(o.chart);
  return sec;
}

function setView(v){VIEW=v;localStorage.setItem('mi50.view',v);
  document.querySelectorAll('#viewseg button').forEach((b)=>b.setAttribute('aria-selected',String(b.dataset.view===v)));
  if(LAST)render(LAST);}
function tab(n){TAB=n;localStorage.setItem('mi50.tab',n);
  $('#tab-monitor').setAttribute('aria-selected',String(n==='monitor'));
  $('#tab-chat').setAttribute('aria-selected',String(n==='chat'));
  MON().hidden=n!=='monitor'; CHAT().parentElement.hidden=n!=='chat';
  $('#viewseg').style.display=n==='monitor'?'inline-flex':'none';
  if(n==='chat')ensureRendered();}

/* The card has three named GPU sensors. junction is the headline because that is the one
   the guard reacts to; edge and HBM2 ride along so the reader can tell which of the three
   a number came from. The names come from temp*_label, so they are the kernel's. */
function tempsSub(y){
  if(!y)return 'no amdgpu sensors';
  const p=[];
  if(has(y.edge_c))p.push('edge '+num(y.edge_c)+' \u00b0C');
  if(has(y.mem_c))p.push('HBM2 '+num(y.mem_c)+' \u00b0C');
  return p.length?p.join(' \u00b7 '):'edge and HBM2 temperature unavailable';
}

/* Monitor: the same card order as MonitorScreen. Cards the MI50 cannot answer are
   kept and labelled Unavailable, which is what the app does for an integrated GPU. */
function render(s){
  LAST=s;
  const y=s.sys,e=s.engine,h=s.history,ts=h.t||[],live=s.live;
  const detail=VIEW==='detailed';
  /* current_link_speed is a signalled rate in GT/s; the reader wants the
     generation that rate corresponds to, not the number itself. */
  const GEN={'2.5':'1','5':'2','5.0':'2','8':'3','8.0':'3','16':'4','16.0':'4','32':'5','32.0':'5','64':'6','64.0':'6'};
  const rate=y&&y.link_speed?y.link_speed.replace(/\s*GT\/s.*/,'').trim():'';
  const link=y&&y.link_speed?('Gen'+(GEN[rate]||Math.round(parseFloat(rate)||0))):'';
  $('#dev').textContent=(y&&y.name?y.name+' \u00b7 '+y.id:'MI50')+(link?' \u00b7 '+link+' x'+y.link_width:'');
  const eng=$('#engine');
  const fresh=s.engine_fresh!==false;
  eng.dataset.state=live?'busy':(e?(fresh?'up':'busy'):'down');
  eng.textContent=e?('engine '+(fresh?'up':'busy, not answering while it works')+' \u00b7 '+num(e.requests_served)+' requests \u00b7 ctx '+ctxLabel(e.max_ctx)
      +(fresh?'':' \u00b7 readings '+(s.engine_age||0)+'s ago'))
    :'engine offline \u2014 or busy: a photo prefill runs about a minute';
  const sel=$('#ctxsel');
  if(sel.options.length===0){(s.ctx_choices||[]).forEach((c)=>{const o=document.createElement('option');o.value=c;o.textContent=Math.round(c/1024)+'K';sel.appendChild(o)});}
  if(e&&e.max_ctx)sel.value=String(e.max_ctx);

  const last=s.requests.length?s.requests[s.requests.length-1]:null;
  const phase=live?(live.phase||'reading'):'idle';
  const wrap=document.createElement('div'); wrap.className='stack';

  /* Model state */
  const state=document.createElement('section'); state.className='st-card monitor-state'; state.setAttribute('aria-label','Model state');
  const head=document.createElement('div'); head.className='monitor-state__head';
  head.innerHTML='<h2 class=h4>Model state</h2><div class="monitor-state__badges">'
    +'<span class="st-badge" data-phase="'+phase+'" data-active="true">'+(live?(phase==='reading'?'Reading':'Generating'):'Idle')+'</span>'
    +(e&&e.mtp?'<span class="st-badge">MTP depth '+e.mtp_depth+'</span>':'')
    +(e&&e.vram_experts!=null?'<span class="st-badge">'+num(e.vram_experts)+'/'+num(e.total_experts)+' experts in VRAM</span>':'')+'</div>'
    +'<div class="monitor-device-selectors"><span class=xs muted>'+(live?'this page is the client':'requests from other clients land in the table when they finish')+'</span></div>';
  const readingLine=document.createElement('div'); readingLine.className='monitor-state__reading small';
  const detail2=live?('sending: '+tokens(live.tokens)+' tokens so far'+(has(live.tps)?' at '+tps(live.tps)+' tok/s':''))
    :(last?('last: '+tokens(last.tg_n)+' tokens at '+tps(last.tg_s)+' tok/s, prompt '+tokens(last.pp_n)+' at '+tps(last.pp_s)+' tok/s'):'no request recorded yet');
  readingLine.innerHTML='<span>'+(live?(phase==='reading'?'Reading the prompt':'Generating'):'Waiting for a request')+'</span><span class="muted num">'+esc(detail2)+'</span>';
  state.appendChild(head); state.appendChild(readingLine);
  state.insertAdjacentHTML('beforeend',bar(live?(phase==='reading'?0:Math.min(100,(live.tokens||0)/10)):0,live?(phase==='reading'?'info':'accent'):'accent'));
  wrap.appendChild(state);

  /* Metrics grid */
  const grid=document.createElement('div'); grid.className='monitor-metrics';
  const decode=(live&&live.phase==='generating')?live.tps:(last?last.tg_s:null);
  const prefill=(live&&live.phase==='reading')?null:(last?last.pp_s:null);
  grid.appendChild(metricCard({label:'Speed',icon:'gauge',source:live?'estimated':(last?'measured':'unavailable'),
    value:tps(decode),unit:has(decode)?'tok/s':'',
    sub:live?(live.phase==='generating'?'Decode now':'Decode this request'):(last?'Decode last request':'Decode'),
    secondary:{value:tps(prefill),unit:has(prefill)?'tok/s':'',sub:live?'Prefill now':(last?'Prefill last request':'Prefill')},
    chart:spark('Speed',h.decode||[],'tok/s',{timestamps:ts,tone:'var(--st-accent)',
      secondary:{data:h.prefill||[],label:'Prefill',tone:'var(--st-chart-prefill)'}})}));
  grid.appendChild(metricCard({label:'GPU load',hint:'Share of the time the GPU had work to do. It does not say how much of its compute is in use.',
    icon:'gpu',source:'sensor',value:num(y&&y.busy),unit:has(y&&y.busy)?'%':'',sub:y?y.name:'No GPU detected',
    chart:spark('GPU load',h.gpu||[],'%',{timestamps:ts,maximum:100})}));
  const vramTotal=y&&y.vram_total?y.vram_total/2**30:null;
  grid.appendChild(metricCard({label:'VRAM',icon:'layers',source:'sensor',
    value:num(y&&y.vram_used!=null?y.vram_used/2**30:null,1),unit:has(y&&y.vram_used)?(has(vramTotal)?'/ '+num(vramTotal,0)+' GB':'GB'):'',
    sub:e?('experts in VRAM: '+num(e.vram_experts)+' of '+num(e.total_experts)):'GPU memory',
    chart:spark('VRAM',h.vram||[],'GB',{timestamps:ts,maximum:vramTotal||undefined})}));
  grid.appendChild(metricCard({label:'CPU',icon:'cpu',source:'measured',value:num(s.cpu_pct),unit:has(s.cpu_pct)?'%':'',
    sub:'load 1m '+num(s.load1,2),chart:spark('CPU utilization',h.cpu||[],'%',{timestamps:ts,maximum:100})}));
  if(detail){
    grid.appendChild(metricCard({label:'GPU temp',hint:'edge / junction / HBM2, named by the kernel; the watchdog stops the engine at junction 95 C, HBM 89 C',
      icon:'thermometer',source:'sensor',value:num(y&&y.junction_c),unit:has(y&&y.junction_c)?'\u00b0C':'',
      sub:tempsSub(y),
      chart:spark('Junction',h.junction||[],'\u00b0C',{timestamps:ts,maximum:95,secondary:{data:h.mem||[],label:'HBM',tone:'var(--st-warn)'}})}));
    grid.appendChild(metricCard({label:'Power',icon:'bolt',source:'sensor',value:num(y&&y.power_w),unit:has(y&&y.power_w)?'W':'',
      sub:(y&&has(y.power_cap_w))?('of '+num(y.power_cap_w)+' W cap'):'GPU power draw',
      chart:spark('GPU power',h.power||[],'W',{timestamps:ts,maximum:(y&&y.power_cap_w)||undefined})}));
    grid.appendChild(metricCard({label:'PCIe',icon:'link',source:y?'sensor':'unavailable',value:link||'\u2014',
      unit:(y&&y.link_width)?'x'+y.link_width:'',
      sub:'amdgpu on gfx906 does not report transfer to the GPU',
      chart:spark('PCIe transfer',[],'MB/s',{timestamps:ts})}));
    grid.appendChild(metricCard({label:'Disk read',icon:'disk',source:'measured',
      value:num(s.disk&&s.disk.read_mbs,1),unit:has(s.disk&&s.disk.read_mbs)?'MB/s':'',
      sub:(s.disk&&has(s.disk.write_mbs))?('Write '+num(s.disk.write_mbs,1)+' MB/s'):'Read throughput',
      chart:spark('Disk read',h.disk||[],'MB/s',{timestamps:ts})}));
  }
  wrap.appendChild(grid);

  /* Readings strip */
  const strip=[];
  if(has(s.energy_wh))strip.push({l:'Energy since page start',v:s.energy_wh>=1000?(num(s.energy_wh/1000,2)+' kWh'):(num(s.energy_wh,1)+' Wh')+' (integrated)'});
  if(y&&has(y.clock_mhz))strip.push({l:'GPU clock',v:num(y.clock_mhz)+' MHz'});
  if(y&&has(y.mem_clock_mhz))strip.push({l:'HBM2 clock',v:num(y.mem_clock_mhz)+' MHz'});
  if(y&&has(y.fan_pct))strip.push({l:'GPU fan',v:num(y.fan_pct)+'%'});
  if(has(s.cpu_temp_c))strip.push({l:'CPU temperature',v:num(s.cpu_temp_c)+'\u00b0C'});
  if(strip.length){const sec=document.createElement('section'); sec.className='st-card monitor-readings';
    sec.innerHTML='<dl>'+strip.map((i)=>'<div><dt>'+esc(i.l)+'</dt><dd class=num>'+esc(i.v)+'</dd></div>').join('')+'</dl>';
    wrap.appendChild(sec);}

  /* Context + requests */
  const row=document.createElement('div'); row.className='monitor-context-requests';
  const ctxSec=document.createElement('section'); ctxSec.className='st-card monitor-context';
  ctxSec.innerHTML='<h2 class=h4>Context fill</h2>';
  const ctxUsed=e&&last?(last.pp_n+last.tg_n):null;
  const ctxMax=e?e.max_ctx:null;
  const ctxPct=pct(ctxUsed,ctxMax);
  const gWrap=document.createElement('div'); gWrap.className='monitor-context__gauge';
  gWrap.appendChild(gauge(ctxPct==null?0:ctxPct,(ctxPct==null?'\u2014':Math.round(ctxPct)+'%'),
    ctxPct==null?'no recorded request usage':(tokens(ctxUsed)+' / '+ctxLabel(ctxMax))));
  ctxSec.appendChild(gWrap);
  ctxSec.insertAdjacentHTML('beforeend','<div class="monitor-bar-reading"><span>Source</span><span class="muted num">last request (Estimated)</span></div>');
  if(e&&e.total_experts){const p=pct(e.vram_experts,e.total_experts);
    ctxSec.insertAdjacentHTML('beforeend','<div class="monitor-bar-reading"><span>Experts in VRAM</span><span class="muted num">'+num(e.vram_experts)+' of '+num(e.total_experts)+'</span></div>'+bar(p));}
  const rp=pct(s.host&&s.host.used_gib,s.host&&s.host.total_gib);
  ctxSec.insertAdjacentHTML('beforeend','<div class="monitor-bar-reading"><span>System RAM</span><span class="muted num">'
    +(has(s.host&&s.host.used_gib)?num(s.host.used_gib,0)+' / '+num(s.host.total_gib)+' GB':'\u2014')+'</span></div>'
    +bar(rp,(has(rp)&&rp>92)?'danger':'accent'));
  if(has(s.rss_gib))ctxSec.insertAdjacentHTML('beforeend','<div class="monitor-bar-reading"><span>Engine RSS</span><span class="muted num">'+num(s.rss_gib,1)+' GiB</span></div>');
  row.appendChild(ctxSec);

  const reqSec=document.createElement('section'); reqSec.className='st-card monitor-requests';
  const anyHit=s.requests.some((r)=>has(r.hit));
  reqSec.innerHTML='<div class="section-toolbar"><h2 class=h4>Recent requests</h2><span class="small muted">'+num(s.requests.length)+' from the engine log</span></div>';
  const tw=document.createElement('div'); tw.className='monitor-request-table';
  let t='<table class="st-table"><thead><tr><th>Time</th><th>Status</th><th class=num>Prompt</th><th class=num>Output</th><th class=num>Tok/s</th>'
    +(anyHit?'<th class=num title="Experts already in GPU memory">VRAM hit rate</th><th class=num>MTP accept</th>':'')
    +'<th class=num title="prompt/prefill speed plus decode: an estimate, the engine does not log duration">Duration</th></tr></thead><tbody>';
  const rows=s.requests.slice().reverse();
  if(!rows.length)t+='<tr><td colspan=7 class=muted>No requests yet</td></tr>';
  for(const r of rows){
    const st=r.finish==='length'?['length','Max tokens']:(r.finish==='stop'||r.finish==='tool_calls')?['done','Done']:[r.finish,r.finish];
    t+='<tr><td>'+esc(r.at?(new Date(r.at).toLocaleTimeString(undefined,{hour:'2-digit',minute:'2-digit',second:'2-digit'})):'\u2014')+'</td>'
      +'<td><span class="request-status" data-state="'+esc(st[0])+'">'+esc(st[1])+'</span></td>'
      +'<td class=num>'+tokens(r.pp_n)+'</td><td class=num>'+tokens(r.tg_n)+'</td><td class=num>'+num(r.tg_s,1)+'</td>'
      +(anyHit?'<td class=num>'+num(r.hit,1)+'%</td><td class=num>'+num(r.mtp,1)+'%</td>':'')
      +'<td class=num>'+dur(r.dur_ms)+'</td></tr>';
  }
  tw.innerHTML=t+'</tbody></table>'; reqSec.appendChild(tw);
  if(s.totals.requests>1){
    reqSec.insertAdjacentHTML('beforeend','<p class="small muted monitor-request-totals">In '+tokens(s.totals.requests)
      +' requests your average output was '+num(s.totals.tg_s,1)+' tok/s and prompt reading '+num(s.totals.pp_s,1)+' tok/s.</p>');}
  row.appendChild(reqSec);
  wrap.appendChild(row);
  wrap.insertAdjacentHTML('beforeend','<p class="xs muted monitor-scope-note">Speed, state and context come from what this page and the engine report. '
    +'GPU readings include all work on this card. The engine does not expose live context use, so Context fill shows the last recorded request.</p>');
  MON().replaceChildren(wrap);
}

/* ------------------------------------------------------------ Chat -------- */
let MSGS=[], PENDING=null, ABORT=null;
function ensureRendered(){if(!CHAT().childElementCount)drawMsgs();}
function md(text){
  /* Escape first, then the two marks the model actually uses; nothing here is HTML. */
  let s=esc(text);
  s=s.replace(/```([\s\S]*?)```/g,(m,c)=>'<pre><code>'+c.replace(/^\n/,'')+'</code></pre>');
  s=s.replace(/`([^`\n]+)`/g,(m,c)=>'<code>'+c+'</code>');
  s=s.replace(/\*\*([^*\n]+)\*\*/g,(m,c)=>'<strong>'+c+'</strong>');
  return s;
}
function bubbleEl(m){
  const wrap=document.createElement('div'); wrap.className='st-msg st-msg--'+(m.role==='user'?'user':'assistant');
  if(m.meta)wrap.dataset.last='true';
  const b=document.createElement('div'); b.className='st-bubble';
  if(m.image){const img=document.createElement('img'); img.src=m.image; img.alt='attached image'; b.appendChild(img);}
  const t=document.createElement('span'); t.className='st-bubble__text';
  /* Assistant text goes through the small markdown pass, which escapes HTML first;
     what the person typed is always shown as plain text. */
  if(m.role==='assistant')t.innerHTML=md(m.content); else t.textContent=m.content;
  b.appendChild(t);
  wrap.appendChild(b);
  if(m.stats){const meta=document.createElement('div'); meta.className='st-msg__meta';
    meta.innerHTML='<span class="response-stats">'+esc(m.stats)+'</span>';
    const act=document.createElement('div'); act.className='st-msg__actions';
    const c=document.createElement('button'); c.className='st-btn st-btn--icon'; c.title='Copy';
    c.innerHTML=icon('copy'); c.onclick=()=>{navigator.clipboard.writeText(m.content);c.innerHTML=icon('check')};
    act.appendChild(c); meta.appendChild(act); wrap.appendChild(meta);}
  return wrap;
}
function drawMsgs(){
  CHAT().replaceChildren(...MSGS.map((m)=>{const el=bubbleEl(m); m.el=el; return el;}));
  CHAT().scrollTop=CHAT().scrollHeight;
}
function setAttach(name){
  const a=$('#attach'); if(!name){a.hidden=true;a.replaceChildren();return;}
  a.hidden=false; const c=document.createElement('span'); c.className='chip';
  c.innerHTML=icon('image')+esc(name);
  const x=document.createElement('button'); x.className='st-btn st-btn--icon'; x.title='Remove'; x.innerHTML=icon('x');
  x.onclick=()=>{PENDING=null;$('#img').value='';setAttach(null)};
  c.appendChild(x); a.replaceChildren(c);
}
function stop(){if(ABORT)ABORT.abort()}
function clearChat(){MSGS=[];localStorage.setItem('mi50.chat',JSON.stringify([]));drawMsgs()}
async function send(){
  const q=$('#q').value.trim(); if(!q||ABORT)return;
  const m={role:'user',content:q,image:PENDING?PENDING.data:null};
  MSGS.push(m); drawMsgs(); $('#q').value='';
  const payload={messages:MSGS.map((x)=>({role:x.role,content:x.image
      ?[{type:'text',text:x.content},{type:'image_url',image_url:{url:x.image}}]:x.content})),
    stream:true,temperature:parseFloat($('#temp').value)||0,max_tokens:parseInt($('#maxtok').value,10)};
  setAttach(null);
  const reply={role:'assistant',content:''}; MSGS.push(reply);
  const el=bubbleEl(reply); reply.el=el; CHAT().appendChild(el); CHAT().scrollTop=CHAT().scrollHeight;
  $('#send').disabled=true; $('#stop').hidden=false;
  const typing=el.querySelector('.st-bubble__text'); typing.innerHTML='<span class=typing><i></i><i></i><i></i></span>';
  ABORT=new AbortController();
  let tokensSeen=0, started=performance.now(), firstAt=null, TIM=null, FIN=null;
  try{
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload),signal:ABORT.signal});
    if(!r.ok||!r.body){const t=await r.text();typing.textContent='error: '+t;finish();return}
    const reader=r.body.getReader(), dec=new TextDecoder(); let buf='';
    for(;;){
      const {value,done}=await reader.read(); if(done)break;
      buf+=dec.decode(value,{stream:true});
      const parts=buf.split('\n'); buf=parts.pop();
      for(const line of parts){
        if(!line.startsWith('data: '))continue;
        const raw=line.slice(6); if(raw==='[DONE]')continue;
        let j; try{j=JSON.parse(raw)}catch(e){continue}
        const d=j.choices&&j.choices[0]&&j.choices[0].delta&&j.choices[0].delta.content;
        if(d){if(firstAt===null)firstAt=performance.now();
          reply.content+=d; tokensSeen+=d.split(/\s+/).filter(Boolean).length||1;
          typing.textContent=reply.content; CHAT().scrollTop=CHAT().scrollHeight;}
        if(j.usage){tokensSeen=j.usage.completion_tokens||tokensSeen}
        if(j.choices&&j.choices[0]&&j.choices[0].finish_reason){FIN=j.choices[0].finish_reason}
        /* The NemoChonk engine reports its own timings in the last chunk; when they
           are there, the stats line is Measured, not a count of the words that arrived. */
        if(j.timings){TIM=j.timings}
      }
    }
    if(!reply.content&&!typing.textContent)typing.textContent='(empty reply)';
    const secs=(performance.now()-started)/1000, gen=firstAt!==null?(performance.now()-firstAt)/1000:secs;
    const speed=(TIM&&has(TIM.predicted_per_second))?TIM.predicted_per_second:tokensSeen/Math.max(gen,.001);
    reply.stats=tokens(tokensSeen)+' tok \u00b7 '+tps(speed)+' tok/s'+((TIM&&has(TIM.predicted_per_second))?'':' (approx)')
      +' \u00b7 '+secs.toFixed(1)+' s total'
      +((TIM&&has(TIM.prompt_per_second))?' \u00b7 prompt '+tps(TIM.prompt_per_second)+' tok/s':'')
      +((TIM&&has(TIM.vram_hit_pct))?' \u00b7 VRAM hit '+num(TIM.vram_hit_pct,0)+'%':'')
      +((TIM&&has(TIM.mtp_accept_pct))?' \u00b7 MTP '+num(TIM.mtp_accept_pct,0)+'%':'');
    /* finish_reason length means the reply ran into the max-tokens number, not that the
       model stopped talking. Say which one it was, on the reply itself. */
    if(FIN==='length')reply.stats+=' \u00b7 cut at max tokens \u2014 raise max tokens and ask again';
    else if(FIN==='tool_calls')reply.stats+=' \u00b7 asked for a tool call';
  }catch(err){
    typing.textContent=reply.content||('error: '+err);
    reply.stats=ABORT.signal.aborted?'stopped':('error: '+err);
  }finally{finish();}
  function finish(){
    ABORT=null; $('#send').disabled=false; $('#stop').hidden=true;
    localStorage.setItem('mi50.chat',JSON.stringify(MSGS.map((m)=>({role:m.role,content:m.content,image:m.image,stats:m.stats}))));
    if(reply.el)reply.el.replaceWith(bubbleEl(reply));
    CHAT().scrollTop=CHAT().scrollHeight;
  }
}

/* ------------------------------------------------------------- boot ------- */
async function tick(){
  try{const s=await (await fetch('/api/stats')).json();
    render(s);
  }catch(err){const e=$('#engine'); e.dataset.state='down'; e.textContent='page cannot reach the page server: '+err}
}
$('#img').addEventListener('change',(ev)=>{const f=ev.target.files[0]; if(!f)return;
  const r=new FileReader(); r.onload=()=>{PENDING={name:f.name,data:r.result}; setAttach(f.name);}; r.readAsDataURL(f);});
$('#q').addEventListener('keydown',(ev)=>{if(ev.key==='Enter'&&(ev.ctrlKey||ev.metaKey))send()});
try{const saved=JSON.parse(localStorage.getItem('mi50.chat')||'[]'); if(Array.isArray(saved))MSGS=saved;}catch(e){}
/* The app keeps the screen and the view in its own store; here the choice is kept
   in localStorage, and a link can ask for one directly (?view=detailed&tab=chat). */
const params=new URLSearchParams(location.search);
if(params.get('view')==='detailed'||params.get('view')==='overview')VIEW=params.get('view');
if(params.get('tab')==='chat'||params.get('tab')==='monitor')TAB=params.get('tab');
setView(VIEW); tab(TAB); tick(); setInterval(tick,2000);
</script>
<!--UI-JS-END-->
</body></html>
"""


# ------------------------------------------------------------------ http -----

def icon_sprite():
    path = os.path.join(HERE, "strata-ui-icons.svg")
    try:
        return open(path, "rb").read()
    except Exception:
        return b"<svg xmlns='http://www.w3.org/2000/svg'></svg>"


def route(path):
    """Which handler answers which path. Query strings are ignored: the page is
    linkable as /?view=detailed&tab=chat, and that is still the page."""
    p = urllib.parse.urlsplit(path).path
    if p in ("/", "/index.html"):
        return "page"
    if p == "/api/stats":
        return "stats"
    if p == "/icons/sprite.svg":
        return "icons"
    if p in ("/api/chat", "/api/restart"):
        return "post"
    return None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        b = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        where = route(self.path)
        if where == "page":
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif where == "stats":
            self._send(200, json.dumps(stats()))
        elif where == "icons":
            self._send(200, icon_sprite(), "image/svg+xml")
        else:
            self._send(HTTPStatus.NOT_FOUND, json.dumps({"error": "not found"}))

    def do_POST(self):
        path = urllib.parse.urlsplit(self.path).path
        if route(self.path) != "post":
            return self._send(HTTPStatus.NOT_FOUND, json.dumps({"error": "not found"}))
        if path == "/api/restart":
            n = int(self.headers.get("Content-Length", 0))
            try:
                ctx = int(json.loads(self.rfile.read(n)).get("ctx", 0))
            except Exception:
                return self._send(400, json.dumps({"error": "bad json"}))
            if ctx not in CTX_CHOICES:
                return self._send(400, json.dumps({"error": "ctx not in allowed set"}))
            home = os.path.expanduser("~/Strata-MI50")
            subprocess.Popen(["bash", "-lc",
                              "%s/mi50-stop.sh >/dev/null 2>&1; CTX=%d %s/mi50-server.sh >/dev/null 2>&1"
                              % (home, ctx, home)])
            return self._send(200, json.dumps({"ok": True, "ctx": ctx}))
        n = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(n))
        except Exception:
            return self._send(400, json.dumps({"error": "bad json"}))
        payload.setdefault("model", "nemochonk-nano-95b")
        payload.setdefault("temperature", 0)
        payload.setdefault("max_tokens", 2048)
        self._proxy_chat(payload)

    def _proxy_chat(self, payload):
        """Forward to the engine, streaming, while tracking the request live.

        The engine gives no in-flight telemetry, so the page that sends the
        request is the only thing that can report phase and running token
        count. Anything counted here is labelled Estimated in the UI.
        """
        host, _, port = ARGS.engine.rsplit("://", 1)[1].partition(":")
        port = int(port or 80)
        body = json.dumps(payload).encode()
        stream = bool(payload.get("stream"))
        live = {"active": True, "mode": "SSE" if stream else "JSON", "started": time.time(),
                "tokens": 0, "phase": "reading", "tps": None}
        with STATE["lock"]:
            STATE["live"] = live
        conn = None
        try:
            conn = http.client.HTTPConnection(host, port, timeout=600)
            conn.request("POST", "/v1/chat/completions", body=body,
                         headers={"Content-Type": "application/json",
                                  "Content-Length": str(len(body))})
            r = conn.getresponse()
            if stream:
                self.send_response(r.status)
                self.send_header("Content-Type", r.getheader("Content-Type") or "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.close_connection = True
                # read1 returns as soon as a chunk arrives; read(4096) would hold the
                # stream until the buffer filled and the browser would get the whole
                # answer at the end, with no live speed and no Stop that feels quick.
                buf = b""
                while True:
                    chunk = r.read1(4096) if hasattr(r, "read1") else r.read(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    # Keep only the bytes of a line that has not ended yet, and count
                    # each completed line once (rescanning a growing tail would count
                    # the same token again on every chunk).
                    buf += chunk
                    lines = buf.split(b"\n")
                    buf = lines.pop()
                    for line in lines:
                        if line.startswith(b"data: ") and line != b"data: [DONE]" and b'"content"' in line:
                            live["tokens"] += 1
                            if live["phase"] == "reading":
                                live["phase"] = "generating"
                    if live["tokens"]:
                        live["tps"] = live["tokens"] / max(0.001, time.time() - live["started"])
            else:
                data = r.read()
                live["phase"] = "generating"
                self._send(r.status, data)
        except Exception as e:
            try:
                self._send(502, json.dumps({"error": str(e)}))
            except Exception:
                pass
        finally:
            if conn:
                conn.close()
            with STATE["lock"]:
                STATE["live"] = None


def selftest():
    """Checks that need no GPU, no engine and no port: page integrity, collectors, JSON."""
    problems = []
    for sentinel in ("<!--UI-CSS-START-->", "<!--UI-CSS-END-->", "<!--UI-JS-START-->", "<!--UI-JS-END-->"):
        if PAGE.count(sentinel) != 1:
            problems.append("missing or duplicated sentinel: " + sentinel)
    css = PAGE.split("<!--UI-CSS-START-->")[1].split("<!--UI-CSS-END-->")[0]
    js = PAGE.split("<!--UI-JS-START-->")[1].split("<!--UI-JS-END-->")[0]
    js = js.replace("<script>", "").replace("</script>", "")   # node wants bare JavaScript
    for name, block in (("css", css), ("js", js)):
        if block.count("{") != block.count("}"):
            problems.append("%s braces unbalanced (%d open, %d close)" % (name, block.count("{"), block.count("}")))
    if "\n" not in js:
        problems.append("js block has no newlines - it was probably flattened")
    # A literal backslash-newline in a JS string is what broke the plain dashboard once.
    for i, line in enumerate(js.splitlines(), 1):
        if line.endswith("\\"):
            problems.append("js line %d ends with a backslash continuation" % i)
    icon_file = os.path.join(HERE, "strata-ui-icons.svg")
    if not os.path.exists(icon_file):
        problems.append("strata-ui-icons.svg is not next to this file")
    jsfile = os.path.join(HERE, ".ui-check.js")
    try:
        open(jsfile, "w", encoding="utf-8").write(js)
        import shutil
        node = shutil.which("node")
        if node:
            r = subprocess.run([node, "--check", jsfile], capture_output=True, text=True)
            if r.returncode != 0:
                last_line = ((r.stderr or "").strip().splitlines() or [""])[-1]
                problems.append("node --check: " + last_line)
            else:
                print("js syntax: node --check passed")
        else:
            print("js syntax: node not found on this machine, skipped")
    finally:
        try:
            os.remove(jsfile)
        except Exception:
            pass
    # Sensor naming: the page (and the guard, which does the same thing in sh) must believe
    # the kernel's label rather than the tempN number. Three fake hwmon directories, so this
    # needs no GPU and runs on any machine.
    import shutil
    import tempfile

    def fake_hwmon(files):
        d = tempfile.mkdtemp(prefix="ui-hwmon-")
        for name, body in files.items():
            open(os.path.join(d, name), "w").write(body + "\n")
        return d

    named = fake_hwmon({"temp1_input": "30000", "temp1_label": "edge",
                        "temp2_input": "32000", "temp2_label": "junction",
                        "temp3_input": "36000", "temp3_label": "mem",
                        "freq1_input": "923000000", "freq2_input": "350000000"})
    got = hwmon_temps(named)
    if (got["edge_c"], got["junction_c"], got["mem_c"], got["temp_src"]) != (30, 32, 36, "labels"):
        problems.append("hwmon_temps by label gave %r" % (got,))
    fq = hwmon_freqs(named)
    if (fq["clock_mhz"], fq["mem_clock_mhz"]) != (923, 350):
        problems.append("hwmon_freqs gave %r" % (fq,))
    # A kernel that numbers them the other way round must not move the names.
    shuffled = fake_hwmon({"temp1_input": "32000", "temp1_label": "junction",
                           "temp2_input": "30000", "temp2_label": "edge",
                           "temp3_input": "36000", "temp3_label": "mem"})
    got = hwmon_temps(shuffled)
    if (got["junction_c"], got["edge_c"]) != (32, 30):
        problems.append("hwmon_temps followed the number, not the label: %r" % (got,))
    unnamed = fake_hwmon({"temp1_input": "30000", "temp2_input": "32000", "temp3_input": "36000"})
    got = hwmon_temps(unnamed)
    if (got["junction_c"], got["mem_c"], got["temp_src"]) != (32, 36, "order-fallback"):
        problems.append("hwmon_temps fallback gave %r" % (got,))
    # Millidegrees is what amdgpu does, but a driver that reported plain degrees must not
    # be divided down to 0, which would quieten both this page and the guard.
    plain = fake_hwmon({"temp1_input": "30", "temp1_label": "edge",
                        "temp2_input": "32", "temp2_label": "junction",
                        "temp3_input": "36", "temp3_label": "mem"})
    got = hwmon_temps(plain)
    if (got["edge_c"], got["junction_c"], got["mem_c"]) != (30, 32, 36):
        problems.append("hwmon_temps treated plain degrees as millidegrees: %r" % (got,))
    for d in (named, shuffled, unnamed, plain):
        shutil.rmtree(d, ignore_errors=True)
    print("sensor naming: label wins over tempN order; freq1=core, freq2=HBM")
    s = stats()
    json.dumps(s)
    # Routing is where a page like this fails in practice: a link with a query
    # string that falls through to the 404 handler shows the reader JSON, not a page.
    for link, want in (("/", "page"), ("/?view=detailed&tab=chat", "page"),
                       ("/api/stats", "stats"), ("/icons/sprite.svg", "icons"),
                       ("/api/chat", "post"), ("/api/restart", "post"), ("/nope", None)):
        if route(link) != want:
            problems.append("route(%r) -> %r, expected %r" % (link, route(link), want))
    print("stats keys ok:", ", ".join(sorted(s)))
    print("gpu readings:", s["sys"])
    if problems:
        for p in problems:
            print("FAIL:", p)
        return 1
    print("selftest passed")
    return 0


def main():
    if ARGS.selftest:
        raise SystemExit(selftest())
    threading.Thread(target=poller, daemon=True).start()
    threading.Thread(target=log_refresher, daemon=True).start()

    class Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    print("NemoChonk MI50 UI on http://%s:%d  (engine %s)" % (ARGS.host, ARGS.port, ARGS.engine))
    Server((ARGS.host, ARGS.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
