@echo off
:loop
echo [%date% %time%] Connecting tunnel...
C:\Windows\System32\OpenSSH\ssh.exe -n -o StrictHostKeyChecking=no -o ServerAliveInterval=10 -o ServerAliveCountMax=2 -R 80:localhost:7877 nokey@localhost.run
echo [%date% %time%] Disconnected, reconnecting...
timeout /t 5 /nobreak > /dev/null
goto loop
