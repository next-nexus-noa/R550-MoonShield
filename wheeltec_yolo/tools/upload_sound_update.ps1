param([string]$RobotHost = '192.168.0.100', [string]$RobotUser = 'wheeltec')
$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$remote = "${RobotUser}@${RobotHost}"
$target = '/home/wheeltec/wheeltec_ros2/src/wheeltec_yolo'
$modules = @('sound_engine.py', 'patrol_sound.py', 'attack_ros.py', 'fast_monster_gate.py') |
    ForEach-Object { Join-Path $packageRoot "wheeltec_yolo\$_" }
& scp @modules "${remote}:${target}/wheeltec_yolo/"
if ($LASTEXITCODE -ne 0) { throw 'Sound module upload failed' }
& scp (Join-Path $PSScriptRoot 'patrol_stack.py') "${remote}:${target}/tools/"
if ($LASTEXITCODE -ne 0) { throw 'Supervisor upload failed' }
& scp (Join-Path $packageRoot 'setup.py') (Join-Path $packageRoot 'package.xml') "${remote}:${target}/"
if ($LASTEXITCODE -ne 0) { throw 'Package metadata upload failed' }
& ssh $remote 'mkdir -p /home/wheeltec/wheeltec_ros2/src/wheeltec_yolo/sounds'
if ($LASTEXITCODE -ne 0) { throw 'Cannot create bundled sound directory' }
$sounds = Get-ChildItem -LiteralPath (Join-Path $packageRoot 'sounds') -Filter '*.wav' |
    ForEach-Object { $_.FullName }
& scp @sounds "${remote}:${target}/sounds/"
if ($LASTEXITCODE -ne 0) { throw 'WAV upload failed' }
Write-Host 'Uploaded. Stop old tasks, build wheeltec_yolo, and restart start_patrol.sh. Existing stack JSON and workspace/sounds overrides were preserved.'
