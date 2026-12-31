#!/usr/bin/env python3
import json, os, re, socket
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=Path('/sys/bus/pci/devices')
HTML=Path(__file__).with_name('index.html').read_bytes()
def read(p):
    try: return p.read_text().strip()
    except OSError: return None
def num(p,scale=1):
    try: return float(read(p))/scale
    except (ValueError,TypeError): return None
def metrics():
    d=ROOT/os.getenv('GPU_PCI','0000:05:00.0')
    if read(d/'vendor')!='0x1002' or not (d/'mem_info_vram_total').exists():
        d=next((p for p in ROOT.iterdir() if read(p/'vendor')=='0x1002' and (p/'mem_info_vram_total').exists()),None)
    if d is None: return {'error':'Keine AMD GPU gefunden'}
    h=next((p for p in (d/'hwmon').glob('hwmon*') if read(p/'name')=='amdgpu'),None)
    def hw(n,s=1): return num(h/n,s) if h else None
    temps={}
    if h:
        for p in h.glob('temp*_input'):
            label=read(h/(p.name.replace('_input','_label')))
            if label: temps[label]=num(p,1000)
    def clock(n):
        for line in (read(d/n) or '').splitlines():
            if '*' in line:
                m=re.search(r'(\d+)\s*mhz',line,re.I)
                if m:return int(m.group(1))
        return None
    power=hw('power1_average',1e6)
    if power is None: power=hw('power1_input',1e6)
    return dict(host=socket.gethostname(),pci=d.name,gpu=num(d/'gpu_busy_percent'),used=num(d/'mem_info_vram_used',2**30),total=num(d/'mem_info_vram_total',2**30),edge=temps.get('edge'),junction=temps.get('junction'),mem=temps.get('mem'),power=power,cap=hw('power1_cap',1e6),core=clock('pp_dpm_sclk'),memory=clock('pp_dpm_mclk'),link=read(d/'current_link_speed'),width=read(d/'current_link_width'))
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path=='/': data=HTML; typ='text/html; charset=utf-8'
        elif self.path=='/api/metrics': data=json.dumps(metrics()).encode(); typ='application/json'
        else: self.send_error(404); return
        self.send_response(200); self.send_header('Content-Type',typ); self.send_header('Cache-Control','no-store'); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
    def log_message(self,*args): pass
if __name__=='__main__': ThreadingHTTPServer((os.getenv('MONITOR_BIND','0.0.0.0'),int(os.getenv('MONITOR_PORT','8075'))),Handler).serve_forever()
