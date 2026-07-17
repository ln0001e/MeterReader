@echo off
title Meter Reader 公网隧道
echo ============================================
echo  启动公网隧道...
echo  保持此窗口打开，关闭即断开连接
echo ============================================
echo.
echo  你的局域网地址: http://10.196.118.3:7878
echo.
echo  正在连接公网隧道，请稍候...
echo.
C:\Windows\System32\OpenSSH\ssh.exe -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -R 80:localhost:7878 serveo.net
echo.
pause
