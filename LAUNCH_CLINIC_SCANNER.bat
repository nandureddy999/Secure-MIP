@echo off
title Mediora AI - Rural Clinic Scanner (Sender Node)
echo ===============================================================================
echo   MEDIORA AI: RURAL CLINIC SCANNER CLIENT (SENDER NODE)
echo   Listening on Web Port 8001 (Transmits over TCP to Hospital Server)
echo ===============================================================================
python run_web_sender.py --port 8001
pause
