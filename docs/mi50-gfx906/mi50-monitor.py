#!/usr/bin/env python3
"""MI50 NemoChonk live monitor. usage: mi50-monitor.py [--once]"""
import glob, json, os, re, subprocess, sys, time, urllib.request

PCI = "/sys/bus/pci/devices/0000:07:00.0"
def rd(p):
    try: return open(p).read().strip()
    except Exception: return ""
def hwmon():
    for h in (glob.glob(PCI + "/device/hwmon/hwmon*") + glob.glob(PCI + "/hwmon/hwmon*") + glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*")):
        if rd(h + "/name") == "amdgpu": return h
    return None
def engine_pid():
    for p in glob.glob("/proc/[0-9]*"):
        try:
            cl = open(p + "/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            if "build-gfx906/strata-nemochonk" in cl and "--port" in cl: return int(p.split("/")[-1])
        except Exception: pass
    return None
def rss_kb(pid):
    for l in open(f"/proc/{pid}/status"):
        if l.startswith("VmRSS"): return int(l.split()[1])
    return 0
def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":", 1); d[k] = int(v.split()[0])
    return d
def last_log(cid):
    try:
        r = subprocess.run(
            ["sudo", "-S", "docker", "logs", "--tail", "120", cid],
            capture_output=True, text=True, input=open(os.path.expanduser("~/.sudo_pw")).read()); return (r.stdout or "") + (r.stderr or "")
    except Exception:
        return ""
def docker_pw(): return os.path.expanduser("~/.sudo_pw")
def fmtbar(x, w=20):
    n = int(round(x / 100 * w)); return "[" + "#" * n + "-" * (w - n) + "]"

def one():
    cid = rd(os.path.expanduser("~/Strata-MI50/.server_cid"))
    pid = engine_pid()
    if not pid:
        print("engine not running - start it: ~/Strata-MI50/mi50-server.sh"); return
    busy = rd(PCI + "/gpu_busy_percent") or "0"
    vu = int(rd(PCI + "/mem_info_vram_used") or 0); vt = int(rd(PCI + "/mem_info_vram_total") or 1)
    h = hwmon()
    tj = int(rd(h + "/temp2_input") or 0) // 1000; tm = int(rd(h + "/temp3_input") or 0) // 1000
    pw = int(rd(h + "/power1_input") or 0) // 1000000
    mi = meminfo(); rss = rss_kb(pid) / (1024 * 1024)
    try:
        hc = json.load(urllib.request.urlopen("http://127.0.0.1:8123/health", timeout=4))
    except Exception:
        hc = {}
    logs = last_log(cid) if cid else ""
    # per-request lines the HTTP server logs: #N JSON|SSE pp=A (X tok/s) tg=B (Y tok/s) hit=Z% mtp=W%
    req = re.findall(r"#(\d+) (JSON|SSE) pp=(\d+) \(([\d.]+) tok/s\) tg=(\d+) \(([\d.]+) tok/s\) "
                     r"hit=([\d.]+)% mtp=([\d.]+)% finish=(\w+)", logs)
    G = 1024 ** 3
    vump = 100 * vu / vt
    print("\x1b[2J\x1b[H" if "--once" not in sys.argv else "", end="")
    print(f"MI50 NemoChonk monitor  {time.strftime('%H:%M:%S')}   (Ctrl+C quits)")
    print(f"GPU  {busy:>3}% {fmtbar(float(busy))}   VRAM {vu/G:.1f}/{vt/G:.1f} GiB ({vump:.0f}%)   {pw} W")
    print(f"temp junction {tj} C / mem {tm} C   (watchdog kills at 95 / 89)")
    print(f"engine RSS {rss:.1f} GiB   host RAM used {100*(mi["MemTotal"]-mi["MemAvailable"])/mi["MemTotal"]:.0f}% ({(mi["MemTotal"]-mi["MemAvailable"])/(1024*1024):.0f} GiB of {mi["MemTotal"]/(1024*1024):.0f})")
    if hc:
        ve, te = hc.get("vram_experts", 0), hc.get("total_experts", 1)
        print(f"requests served {hc.get('requests_served')}   ctx max {hc.get('max_ctx')}   "
              f"experts in VRAM {ve}/{te} ({100*ve/te:.0f}%)   MTP {'on d'+str(hc.get('mtp_depth')) if hc.get('mtp') else 'off'}")
    if req:
        r = req[-1]
        print(f"request #{r[0]} ({r[1]}): prompt {r[2]} tok @ {r[3]} tok/s   "
              f"decode {r[4]} tok @ {r[5]} tok/s")
        print(f"expert VRAM hit {r[6]}%   MTP accept {r[7]}%   finish {r[8]}")

if "--once" in sys.argv:
    one()
else:
    try:
        while True:
            one(); print(); time.sleep(2.0)
    except KeyboardInterrupt:
        pass
