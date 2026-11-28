#!/usr/bin/env bash
# Launch Rural Clinic Scanner & Adversarial Attack Lab (Machine 2 / Sender Node)
set -e
cd "$(dirname "$0")"
echo "==============================================================================="
echo "  MEDIORA AI: RURAL CLINIC SCANNER CLIENT (SENDER NODE)"
echo "==============================================================================="
python3 run_web_sender.py --port 8001
