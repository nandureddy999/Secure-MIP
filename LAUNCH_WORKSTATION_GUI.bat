@echo off
title Secure_MIP Research Workstation - CN & Clinical AI Console
echo ======================================================================
echo   Launching Secure_MIP Medical Imaging & Security Workstation...
echo   Active Model: Saud Tier 3 Champion (Soft-Segmented ResNet-50)
echo   Certified Metrics: 96.00%% Accuracy, 98.78%% Sensitivity, 0.8605 MCC
echo   Security: MIP-SEC-v1.0 (AES-256-GCM + Ed25519 + Fragile Watermarking)
echo ======================================================================
echo.
cd /d "%~dp0"
python -m app.main --tab 5
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Workstation failed to launch or exited with error code %ERRORLEVEL%.
    pause
)
