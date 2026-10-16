@echo off
title SatQuery AI - GeoTIFF Pipeline Server
echo ========================================================
echo   Starting SatQuery AI Server (FastAPI + Rasterio)
echo   URL: http://127.0.0.1:8000
echo ========================================================
"C:\Program Files\Python314\python.exe" -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
pause
