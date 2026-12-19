#!/bin/bash
# Stop the MI50 server (container self-removes; --rm)
[ -f ~/Strata-MI50/.server_cid ] && sudo -S < ~/.sudo_pw docker stop $(cat ~/Strata-MI50/.server_cid) 2>/dev/null
pkill -f "work/[t]empwatch" 2>/dev/null
echo stopped
