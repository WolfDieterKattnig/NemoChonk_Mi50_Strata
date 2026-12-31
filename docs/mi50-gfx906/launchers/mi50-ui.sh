#!/bin/bash
# Start the MI50 build of the original Strata Monitor and Chat pages on
# http://<this-host>:8124. Opt-in: it uses the same port as the plain dashboard,
# so it refuses to start if something already answers there rather than stopping
# a server you started yourself. Stop: ~/Strata-MI50/mi50-ui-stop.sh
UI_DIR=${UI_DIR:-$HOME/Strata-MI50/work/nemochonk/docs/mi50-gfx906}
[ -f "$UI_DIR/strata_ui.py" ] || UI_DIR=$HOME/Strata-MI50
PIDF=$HOME/Strata-MI50/.ui_pid
# Stop our own previous run by pid, not by pattern: a pattern that also appears in the
# caller's own command line (an ssh one-liner that copies these files, say) makes the
# launcher kill the very shell running it.
if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
  kill "$(cat "$PIDF")" 2>/dev/null; sleep 1
fi
if curl -s -m 2 -o /dev/null http://127.0.0.1:8124/api/stats; then
  echo "port 8124 already answers: stop it first (~/Strata-MI50/mi50-dashboard-stop.sh for the plain dashboard)"
  exit 1
fi
setsid nohup python3 "$UI_DIR/strata_ui.py" --port 8124 --host 0.0.0.0 \
  --cid-file "$HOME/Strata-MI50/.server_cid" >> "$HOME/Strata-MI50/ui.out" 2>&1 &
sleep 3
RUNNING=$(pgrep -f "strata_ui[.]py --port 8124" | head -1)
[ -n "$RUNNING" ] && echo "$RUNNING" > "$PIDF"
curl -s -m 3 http://127.0.0.1:8124/api/stats >/dev/null && \
  echo "UI up: http://$(hostname -I | awk '{print $1}'):8124  (pid ${RUNNING:-?}, log: ~/Strata-MI50/ui.out)" || \
  { echo "failed:"; tail -5 "$HOME/Strata-MI50/ui.out"; }
