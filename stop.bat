@echo off
title Image Search Engine - Stop
echo [*] Searching for Image Search Engine on port 5000...

:: 查找占用 5000 端口的进程 PID 并杀掉
for /f "tokens=5" %%a in ('netstat -aon ^| find "LISTENING" ^| findstr ":5000"') do (
    echo [*] Found process with PID %%a. Terminating...
    taskkill /F /PID %%a
    echo [+] Successfully stopped the server.
    pause
    exit /b
)

echo [!] No process found listening on port 5000.
pause
