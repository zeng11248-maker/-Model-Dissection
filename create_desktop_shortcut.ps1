$ErrorActionPreference = 'Stop'
$workbenchRoot = $PSScriptRoot
$pythonExe = Join-Path $workbenchRoot 'runtime\pythonw.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { $pythonExe = Join-Path $workbenchRoot '.venv\Scripts\pythonw.exe' }
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Run setup.cmd first, or use the portable release.' }
$shellObject = New-Object -ComObject WScript.Shell
$shortcutPath = Join-Path ([Environment]::GetFolderPath('Desktop')) '模型拆解工作台-社区版.lnk'
$shortcut = $shellObject.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $pythonExe
$shortcut.Arguments = '"' + (Join-Path $workbenchRoot 'launcher.py') + '"'
$shortcut.WorkingDirectory = $workbenchRoot
$shortcut.IconLocation = (Join-Path $env:SystemRoot 'System32\shell32.dll') + ',22'
$shortcut.Save()
Write-Output $shortcutPath
