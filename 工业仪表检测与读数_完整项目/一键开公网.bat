@echo off
title Meter Reader 公网隧道

echo ============================================
echo  正在启动公网隧道...
echo  首次使用可能需要安装OpenSSH
echo ============================================
echo.

REM 检查 ssh 命令
where ssh >/dev/null 2>/dev/null
if %errorlevel% neq 0 (
    echo [错误] 未找到 SSH 命令
    echo 请安装 OpenSSH 客户端：
    echo 设置 - 应用 - 可选功能 - 添加功能 - OpenSSH 客户端
    pause
    exit /b
)

echo 正在连接 serveo.net 隧道...
echo 保持此窗口打开，关闭即断开
echo.

:loop
C:\Windows\System32\OpenSSH\ssh.exe -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -R 80:localhost:7878 serveo.net
echo [%date% %time%] 连接断开，5秒后重连...
ping -n 5 127.0.0.1 >/dev/null
goto loop
