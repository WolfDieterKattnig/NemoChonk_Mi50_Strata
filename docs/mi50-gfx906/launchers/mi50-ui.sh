#!/bin/bash
# Start the MI50 build of the original Strata Monitor and Chat pages on
# http://<this-host>:8124. Opt-in: it uses the same port as the plain dashboard,
# so it refuses to start if something already answers there rather than stopping
# a server you started yourself. Stop: ~/Strata-MI50/mi50-ui-stop.sh
UI_DIR=${UI_DIR:-$HOME/Strata-MI50/work/nemochonk/docs/mi50-gfx906}
[ -f "$UI_DIR/strata_ui.py" ] || UI_DIR=$HOME/Strata-MI50
pkill -f "[s]trata_ui.py" 2>/dev/null
if curl -s -m 2 -o /dev/null http://127.0.0.1:8124/api/stats; then
  echo "port 8124 already answers: stop it first (~/Strata-MI50/mi50-dashboard-stop.sh for the plain dashboard)"
  exit 1
fi
setsid nohup python3 "$UI_DIR/strata_ui.py" --port 8124 --host 0.0.0.0 \
  --cid-file "$HOME/Strata-MI50/.server_cid" >> "$HOME/Strata-MI50/ui.out" 2>&1 &
sleep 3
curl -s -m 3 http://127.0.0.1:8124/api/stats >/dev/null && \
  echo "UI up: http://$(hostname -I | awk '{print $1}'):8124  (log: ~/Strata-MI50/ui.out)" || \
  { echo "failed:"; tail -5 "$HOME/Strata-MI50/ui.out"; }
