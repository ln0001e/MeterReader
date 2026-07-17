@echo off
title Meter Reader 公网隧道管理器
echo ============================================
echo  公网隧道管理器
echo  此窗口最小化即可，不要关闭
echo  关闭窗口 = 断开公网
echo ============================================
echo.

set URL_FILE=%USERPROFILE%\Desktop\公网URL.txt
set LOG_FILE=%TEMP%\tunnel_log.txt

echo 隧道状态：正在连接... > %URL_FILE%

:loop
C:\Windows\System32\OpenSSH\ssh.exe -o StrictHostKeyChecking=no -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -R 80:localhost:7878 serveo.net 2>&1 | findstr "serveousercontent" > %TEMP%\last_url.txt
if exist %TEMP%\last_url.txt (
    for /f "delims=" %%i in (%TEMP%\last_url.txt) do (
        echo 公网地址：%%i > %URL_FILE%
        echo 更新时间：%date% %time% >> %URL_FILE%
        echo. >> %URL_FILE%
        echo 将此链接发给任何人即可访问。 >> %URL_FILE%
        echo 如果链接打不开，请关闭本窗口重新运行。 >> %URL_FILE%
    )
)
echo [%date% %time%] 断开，5秒后重连... >> %LOG_FILE%
timeout /t 5 /nobreak > /dev/null
goto loop
