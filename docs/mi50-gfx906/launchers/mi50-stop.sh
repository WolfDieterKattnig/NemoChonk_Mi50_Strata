#!/bin/bash
# Stop the MI50 server (named container nc-mi50; kept on crash for log forensics)
sudo -S < ~/.sudo_pw docker stop nc-mi50 $(cat ~/Strata-MI50/.server_cid 2>/dev/null) 2>/dev/null | head -1
sudo -S < ~/.sudo_pw docker rm nc-mi50 >/dev/null 2>&1
pkill -f "work/[t]empwatch" 2>/dev/null
echo stopped
