#!/usr/bin/env bash
# Launch Central Hospital AI Tele-Radiology Workstation (Machine 1 / Receiver Node)
set -e
cd "$(dirname "$0")"
echo "==============================================================================="
echo "  MEDIORA AI: CENTRAL HOSPITAL WORKSTATION (RECEIVER NODE)"
echo "==============================================================================="
python3 run_web_receiver.py --http-port 8000 --tcp-port 9999
