#!/usr/bin/env python3
"""NemoChonk MI50 web dashboard: live metrics + chat window.

Single file, Python 3 standard library only. Run on the MI50 host:
    python3 dashboard.py [--port 8124] [--host 0.0.0.0] [--engine http://127.0.0.1:8123]
Metrics come from amdgpu sysfs, the engine's /health, /proc and the engine's
docker logs (needs docker access; falls back gracefully without it).
Chat requests are proxied to the engine, so the browser needs no CORS access.
"""
import argparse, glob, http.client, http.server, json, os, re, socketserver, subprocess, threading, time, urllib.request

STATE = {"lock": threading.Lock(), "log": [], "last_req": None}

def parse_args():
    a = argparse.ArgumentParser()
    a.add_argument("--port", type=int, default=8124)
    a.add_argument("--host", default="0.0.0.0")
    a.add_argument("--engine", default="http://127.0.0.1:8123")
    a.add_argument("--cid-file", default=os.path.expanduser("~/Strata-MI50/.server_cid"))
    a.add_argument("--log-lines", type=int, default=400)
    return a.parse_args()

ARGS = parse_args()

CTX_CHOICES = (33024, 65536, 131072, 262144)  # tested ladder; engine accepts any <= model max (1M metadata)

def rd(p):
    try: return open(p).read().strip()
    except Exception: return ""

def sysfs():
    base = "/sys/bus/pci/devices/0000:07:00.0"
    if not os.path.isdir(base):
        for d in glob.glob("/sys/bus/pci/devices/*"):
            if rd(d + "/class") == "0x030000" and rd(d + "/vendor") == "0x1002":
                base = d; break
    hw = None
    for h in glob.glob(base + "/hwmon/hwmon*") + glob.glob(base + "/device/hwmon/hwmon*"):
        if rd(h + "/name") == "amdgpu": hw = h; break
    def num(p):
        v = rd(p)
        return int(v) if v.lstrip("-").isdigit() else None
    return {
        "busy": num(base + "/gpu_busy_percent"),
        "vram_used": num(base + "/mem_info_vram_used"),
        "vram_total": num(base + "/mem_info_vram_total"),
        "junction_c": (num(hw + "/temp2_input") or 0) // 1000 if hw else None,
        "mem_c": (num(hw + "/temp3_input") or 0) // 1000 if hw else None,
        "power_w": (num(hw + "/power1_input") or 0) // 1000000 if hw else None,
    }

def engine_pid():
    for p in glob.glob("/proc/[0-9]*"):
        try:
            cl = open(p + "/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            if "strata-nemochonk" in cl and "--port" in cl: return int(p.rsplit("/", 1)[-1])
        except Exception: pass
    return None

def engine_rss_gib():
    pid = engine_pid()
    if not pid: return None
    for l in open(f"/proc/{pid}/status"):
        if l.startswith("VmRSS"): return round(int(l.split()[1]) / 1048576.0, 1)
    return None

def meminfo():
    d = {}
    for l in open("/proc/meminfo"):
        k, v = l.split(":", 1); d[k] = int(v.split()[0])
    return d

def engine_health():
    try:
        return json.load(urllib.request.urlopen(ARGS.engine + "/health", timeout=3))
    except Exception:
        return None

def refresh_request_log():
    cid = rd(ARGS.cid_file)
    if not cid: return
    cmd = ["docker", "logs", "--tail", str(ARGS.log_lines), cid]
    if os.path.exists(os.path.expanduser("~/.sudo_pw")):
        cmd = ["sudo", "-S"] + cmd
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           input=(open(os.path.expanduser("~/.sudo_pw")).read()
                                  if os.path.exists(os.path.expanduser("~/.sudo_pw")) else ""))
        logs = (r.stdout or "") + (r.stderr or "")
    except Exception:
        return
    req = re.findall(r"#(\d+) (JSON|SSE) pp=(\d+) \(([\d.]+) tok/s\) tg=(\d+) \(([\d.]+) tok/s\) "
                     r"hit=([\d.]+)% mtp=([\d.]+)% finish=(\w+)", logs)
    with STATE["lock"]:
        STATE["log"] = [
            {"n": int(a[0]), "mode": a[1], "pp_n": int(a[2]), "pp_s": float(a[3]),
             "tg_n": int(a[4]), "tg_s": float(a[5]), "hit": float(a[6]),
             "mtp": float(a[7]), "finish": a[8]} for a in req][-40:]
        STATE["last_req"] = STATE["log"][-1] if STATE["log"] else None

def stats():
    mi = meminfo()
    return {"t": time.time(), "sys": sysfs(), "rss_gib": engine_rss_gib(),
            "host_used_gib": round((mi["MemTotal"] - mi["MemAvailable"]) / 1048576, 0),
            "host_total_gib": round(mi["MemTotal"] / 1048576, 0),
            "engine": engine_health(),
            "requests": STATE["log"]}

HTML = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NemoChonk MI50</title>
<style>
 body{font:14px/1.5 system-ui,sans-serif;background:#101418;color:#dde3ea;margin:0}
 header{padding:14px 20px;background:#161c23;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
 h1{font-size:17px;margin:0}.tab{padding:6px 14px;border-radius:6px;cursor:pointer;background:#222a34}
 .tab.on{background:#2e7d4f}main{padding:18px;max-width:1100px;margin:0 auto}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
 .card{background:#161c23;border-radius:10px;padding:14px}
 .card h3{margin:0 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:.07em;color:#8aa}
 .big{font-size:26px;font-weight:600}.ok{color:#7fd49a}warn{color:#e6b455}.bad{color:#e67e7e}
 .bar{height:8px;background:#26303b;border-radius:4px;overflow:hidden;margin-top:6px}
 .bar i{display:block;height:100%;background:#2e7d4f}
 table{border-collapse:collapse;width:100%;font-size:13px}
 td,th{padding:5px 8px;text-align:right;border-bottom:1px solid #222a34}
 th:first-child,td:first-child{text-align:left}
 #chat{display:flex;flex-direction:column;height:calc(100vh - 130px)}
 #msgs{flex:1;overflow-y:auto;display:flex;flex-direction:column;gap:10px;padding-bottom:10px}
 .msg{max-width:78%;padding:10px 12px;border-radius:10px;white-space:pre-wrap}
 .u{align-self:flex-end;background:#274b66}.a{align-self:flex-start;background:#1d252e}
 .meta{font-size:11px;color:#8aa;margin-top:6px}
 #in{display:flex;gap:8px}#in textarea{flex:1;background:#161c23;color:#dde3ea;border:1px solid #2a3542;
  border-radius:8px;padding:10px;resize:none;height:54px;font:inherit}
 button{background:#2e7d4f;color:#fff;border:0;border-radius:8px;padding:10px 16px;cursor:pointer}
 button:disabled{opacity:.5}
</style></head><body>
<header><h1>NemoChonk Nano-95B &middot; MI50</h1>
 <div class=tab id=t1 onclick="tab(1)">Dashboard</div>
 <div class=tab id=t2 onclick="tab(2)">Chat</div>
 <span id=eng style="color:#8aa"></span>
 <span style="margin-left:auto"></span>
 <label style="color:#8aa">context</label>
 <select id=ctxsel style="background:#161c23;color:#dde3ea;border:1px solid #2a3542;border-radius:6px;padding:6px"></select>
 <button onclick="applyCtx()" style="padding:6px 12px">apply</button>
 <span id=rstatus style="color:#e6b455"></span></header>
<main><div id=dash class=grid></div>
 <div id=tbl style="margin-top:14px"></div>
 <div id=chat style="display:none">
  <div id=msgs></div>
  <div id=in><input type=file id=img accept="image/*" style="display:none">
  <button onclick="document.getElementById('img').click()" title="attach image (must be the first message)" style="background:#274b66">&#128206;</button>
  <textarea id=q placeholder="Ask NemoChonk... (Ctrl+Enter sends). Clip = image, attach it with the FIRST message."></textarea>
  <button id=send onclick="send()">Send</button></div>
  <div id=imgs style="font-size:11px;color:#8aa"></div>
 </div></main>
<script>
let cur=1; function tab(n){cur=n;document.getElementById('t1').className='tab'+(n==1?' on':'');
 document.getElementById('t2').className='tab'+(n==2?' on':'');
 document.getElementById('dash').style.display=n==1?'grid':'none';
 document.getElementById('tbl').style.display=n==1?'block':'none';
 document.getElementById('chat').style.display=n==2?'flex':'none';}
const g=v=>v==null?'-':v;
function card(t,b,v,w){return `<div class=card><h3>${t}</h3><div class="big ${w?'':'ok'}">${b}</div>${v!=null?`<div class=bar><i style="width:${Math.min(100,v)}%"></i></div>`:''}</div>`}
async function tick(){
 if(cur!=1)return;
 try{const s=await (await fetch('/api/stats')).json();const y=s.sys,e=s.engine;
  const warn=y.junction_c!=null&&y.junction_c>=85;
  document.getElementById('eng').textContent=e?`engine up &middot; ${e.requests_served} requests &middot; ctx ${e.max_ctx}`:'engine offline (reloading?)';
  if(e&&[...sel.options].some(o=>+o.value==e.max_ctx))sel.value=e.max_ctx;
  document.getElementById('rstatus').textContent='';
  document.getElementById('dash').innerHTML =
    card('GPU busy',(y.busy??'-')+'%',y.busy)+
    card('VRAM',(y.vram_used/2**30).toFixed(1)+'/'+(y.vram_total/2**30).toFixed(1)+' GiB',100*y.vram_used/y.vram_total)+
    card('junction',(y.junction_c??'-')+' C',y.junction_c,warn)+
    card('HBM',(y.mem_c??'-')+' C',y.mem_c,y.mem_c!=null&&y.mem_c>=80)+
    card('power',(y.power_w??'-')+' W',null)+
    card('engine RAM',g(s.rss_gib)+' GiB',null)+
    card('host RAM',s.host_used_gib+'/'+s.host_total_gib+' GiB',100*s.host_used_gib/s.host_total_gib)+
    card('experts in VRAM',e?e.vram_experts+'/'+e.total_experts:'-',e?100*e.vram_experts/e.total_experts:null);
  document.getElementById('tbl').innerHTML =
   `<table><tr><th>#</th><th>mode</th><th>prompt tok</th><th>pp tok/s</th><th>gen tok</th><th>tg tok/s</th><th>expert hit</th><th>MTP acc</th></tr>`+
   s.requests.slice().reverse().map(r=>`<tr><td>${r.n}</td><td>${r.mode}</td><td>${r.pp_n}</td><td>${r.pp_s}</td><td>${r.tg_n}</td><td>${r.tg_s}</td><td>${r.hit}%</td><td>${r.mtp}%</td></tr>`).join('')+'</table>';
 }catch(err){document.getElementById('eng').textContent='dashboard error: '+err}}
setInterval(tick,2000);tick();
const CTXS=[33024,65536,131072,262144];
const sel=document.getElementById('ctxsel');
CTXS.forEach(c=>{const o=document.createElement('option');o.value=c;o.textContent=(c/1024)+'K';sel.appendChild(o)});
function applyCtx(){if(!confirm('Restart the engine with context '+sel.value+' tokens?\\nCurrent chats are interrupted (~2-3 min reload).'))return;
 fetch('/api/restart',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ctx:+sel.value})});
 document.getElementById('rstatus').textContent='restarting...';}
let IMG=null;
document.getElementById('img').addEventListener('change',e=>{const f=e.target.files[0];if(!f)return;
 if(M.length){alert('Attach images only as the FIRST message of a conversation (engine prefix cache). Reload the page to start a new one.');e.target.value='';return}
 const r=new FileReader();r.onload=()=>{IMG=r.result;document.getElementById('imgs').textContent='image attached: '+f.name};r.readAsDataURL(f);});
const M=[];
function bubble(r){const d=document.createElement('div');d.className='msg '+r.role;
 d.textContent=r.content;if(r.meta){const m=document.createElement('div');m.className='meta';m.textContent=r.meta;d.appendChild(m)}
 document.getElementById('msgs').appendChild(d);document.getElementById('msgs').scrollTop=1e9;}
async function send(){const q=document.getElementById('q').value.trim();if(!q)return;
 document.getElementById('q').value='';document.getElementById('send').disabled=true;
 let content=q;
 if(IMG){content=[{type:'text',text:q},{type:'image_url',image_url:{url:IMG}}];
  bubble({role:'u',content:q+'\\n[image attached]'});IMG=null;document.getElementById('imgs').textContent='';
  document.getElementById('img').value='';}
 else bubble({role:'u',content:q});
 M.push({role:'user',content});
 try{const r=await (await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},
   body:JSON.stringify({messages:M,temperature:0,max_tokens:512})})).json();
  const t=r.choices[0].message.content;M.push({role:'assistant',content:t});
  const u=r.usage||{};const tg=r.timings;
  bubble({role:'a',content:t,meta:`${u.completion_tokens??'?'} tok${tg?' @ '+tg.predicted_per_second.toFixed(1)+' tok/s':''} &middot; prompt ${u.prompt_tokens??'?'}`});
 }catch(e){bubble({role:'a',content:'error: '+e})}
 document.getElementById('send').disabled=false;}
document.getElementById('q').addEventListener('keydown',e=>{if(e.key=='Enter'&&(e.ctrlKey||e.metaKey))send()});
</script></body></html>"""

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, ctype="application/json"):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)
    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, HTML, "text/html; charset=utf-8")
        elif self.path == "/api/stats":
            self._send(200, json.dumps(stats()))
        else:
            self._send(404, json.dumps({"error": "not found"}))
    def do_POST(self):
        if self.path == "/api/restart":
            n = int(self.headers.get("Content-Length", 0))
            try:
                ctx = int(json.loads(self.rfile.read(n)).get("ctx", 0))
            except Exception:
                return self._send(400, json.dumps({"error": "bad json"}))
            if ctx not in CTX_CHOICES:
                return self._send(400, json.dumps({"error": "ctx not in allowed set"}))
            home = os.path.expanduser("~/Strata-MI50")
            subprocess.Popen(["bash", "-lc",
                f"{home}/mi50-stop.sh >/dev/null 2>&1; CTX={ctx} {home}/mi50-server.sh >/dev/null 2>&1"])
            return self._send(200, json.dumps({"ok": True, "ctx": ctx}))
        if self.path != "/api/chat":
            return self._send(404, json.dumps({"error": "not found"}))
        n = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(n)
        try:
            payload = json.loads(body)
        except Exception:
            return self._send(400, json.dumps({"error": "bad json"}))
        payload.setdefault("model", "nemochonk-nano-95b")
        payload.setdefault("temperature", 0)
        payload.setdefault("max_tokens", 512)
        url = ARGS.engine.rstrip("/") + "/v1/chat/completions"
        req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                self._send(200, r.read())
        except urllib.error.HTTPError as e:
            self._send(e.code, e.read())
        except Exception as e:
            self._send(502, json.dumps({"error": str(e)}))

def poller():
    while True:
        refresh_request_log()
        time.sleep(2)

def main():
    threading.Thread(target=poller, daemon=True).start()
    class S(http.server.ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True
    print(f"dashboard on http://{ARGS.host}:{ARGS.port}  (engine {ARGS.engine})")
    S((ARGS.host, ARGS.port), H).serve_forever()

if __name__ == "__main__":
    main()
