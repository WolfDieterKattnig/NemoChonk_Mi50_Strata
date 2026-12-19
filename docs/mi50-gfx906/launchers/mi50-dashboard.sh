#!/bin/bash
# Start the NemoChonk MI50 web dashboard (metrics + chat) on http://<this-host>:8124
# Stop: ~/Strata-MI50/mi50-dashboard-stop.sh
pkill -f "[d]ashboard.py" 2>/dev/null
setsid nohup python3 ~/Strata-MI50/work/nemochonk/docs/mi50-gfx906/dashboard.py \
  --port 8124 --host 0.0.0.0 >> ~/Strata-MI50/dashboard.out 2>&1 &
sleep 2
curl -s -m 3 http://127.0.0.1:8124/api/stats >/dev/null && \
  echo "dashboard up: http://$(hostname -I | awk '{print $1}'):8124  (log: ~/Strata-MI50/dashboard.out)" || \
  { echo "failed:"; tail -5 ~/Strata-MI50/dashboard.out; }
