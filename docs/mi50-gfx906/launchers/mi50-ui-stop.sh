#!/bin/sh
# Stop only the Monitor/Chat UI; the engine and the plain dashboard are left alone.
# Pid first, pattern only as a fallback (a pattern that appears in the caller's own
# command line would otherwise kill the caller).
PIDF=$HOME/Strata-MI50/.ui_pid
PID=$(cat "$PIDF" 2>/dev/null)
if [ -n "$PID" ] && kill -0 "$PID" 2>/dev/null; then
  kill "$PID" && echo "UI stopped (pid $PID)"
  rm -f "$PIDF"
else
  pkill -f "strata_ui[.]py" && echo "UI stopped" || echo "UI not running"
  rm -f "$PIDF"
fi
