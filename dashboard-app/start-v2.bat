@echo off
:: Dashboard v2: data backend (8000), flood simulator (8092) and page (5173), each in its own window
start "Backend" cmd /k "cd /d %~dp0backend && python -m uvicorn main:app --port 8000"
start "Simulator" cmd /k "cd /d %~dp0.. && python -u twin_viewer\server.py"
start "Dashboard" cmd /k "cd /d %~dp0frontend-v2 && npm run dev"
echo Open http://localhost:5173 when all three windows are ready.
