@echo off
title Mediora AI - Central Hospital Workstation (Receiver Node)
echo ===============================================================================
echo   MEDIORA AI: CENTRAL HOSPITAL WORKSTATION (RECEIVER NODE)
echo   Listening on Web Port 8000 ^& TCP Port 9999
echo ===============================================================================
python run_web_receiver.py --http-port 8000 --tcp-port 9999
pause
