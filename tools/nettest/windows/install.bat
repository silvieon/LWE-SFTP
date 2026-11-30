@echo off
rem First-boot provisioning for the LWE-SFTP Windows test VM
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Continue';" ^
  "if (-not (Get-Service sshd -ErrorAction SilentlyContinue)) { Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0 };" ^
  "Set-Service sshd -StartupType Automatic; Start-Service sshd;" ^
  "New-NetFirewallRule -Name sshd-in -DisplayName sshd -Protocol TCP -LocalPort 22 -Action Allow -Direction Inbound -ErrorAction SilentlyContinue;" ^
  "New-NetFirewallRule -Name lsftpd-in -DisplayName lsftpd -Protocol TCP -LocalPort 4422-4430 -Action Allow -Direction Inbound;" ^
  "Copy-Item C:\OEM\admin_key.pub C:\ProgramData\ssh\administrators_authorized_keys -Force;" ^
  "icacls C:\ProgramData\ssh\administrators_authorized_keys /inheritance:r /grant 'Administrators:F' /grant 'SYSTEM:F';" ^
  "New-ItemProperty -Path HKLM:\SOFTWARE\OpenSSH -Name DefaultShell -Value 'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe' -PropertyType String -Force;" ^
  "Invoke-WebRequest https://www.python.org/ftp/python/3.13.1/python-3.13.1-amd64.exe -OutFile C:\py.exe -UseBasicParsing;" ^
  "Start-Process C:\py.exe -ArgumentList '/quiet','InstallAllUsers=1','PrependPath=1','Include_test=0' -Wait;" ^
  "Restart-Service sshd" > C:\OEM\install.log 2>&1
