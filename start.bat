@echo off
title Image Search Engine - Server
echo [*] Starting Image Search Engine...

:: 设置环境变量防止某些库冲突
set KMP_DUPLICATE_LIB_OK=TRUE

:: 检查虚拟环境是否存在
if exist venv\Scripts\activate.bat (
    echo [*] Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo [!] Virtual environment 'venv' not found. Attempting to run with system python...
)

:: 启动服务器
python manage.py run
pause
