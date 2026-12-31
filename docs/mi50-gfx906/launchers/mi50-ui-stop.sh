#!/bin/sh
# Stop only the Monitor/Chat UI; the engine and the plain dashboard are left alone.
pkill -f "[s]trata_ui.py" && echo "UI stopped" || echo "UI not running"
