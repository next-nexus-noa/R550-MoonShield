param(
    [string]$RobotHost = '192.168.0.100',
    [string]$RobotUser = 'wheeltec'
)
$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$remote = "${RobotUser}@${RobotHost}"
$target = '/home/wheeltec/wheeltec_ros2/src/wheeltec_yolo'
$moduleFiles = @('patrol_planner.py', 'environment_monitor.py', 'semantic_registry.py',
    'contact_escape.py', 'observation_planner.py', 'object_lifecycle.py', 'dynamic_object_monitor.py',
    'attack_controller.py', 'attack_ros.py', 'fast_monster_gate.py', 'sound_engine.py', 'patrol_sound.py') |
    ForEach-Object { Join-Path $packageRoot "wheeltec_yolo\$_" }
& scp @moduleFiles "${remote}:${target}/wheeltec_yolo/"
if ($LASTEXITCODE -ne 0) { throw 'Python module upload failed' }
$toolFiles = @('start_patrol.sh', 'patrol_stack.py', 'make_patrol_nav_params.py', 'patch_backup_frame.py',
    'semantic_map_bridge.py', 'semantic_nav_params.py') |
    ForEach-Object { Join-Path $PSScriptRoot $_ }
& scp @toolFiles "${remote}:${target}/tools/"
if ($LASTEXITCODE -ne 0) { throw 'Startup tool upload failed' }
& scp (Join-Path $packageRoot 'config\patrol_stack.json') "${remote}:${target}/config/"
if ($LASTEXITCODE -ne 0) { throw 'Configuration upload failed' }
& scp (Join-Path $packageRoot 'setup.py') (Join-Path $packageRoot 'package.xml') "${remote}:${target}/"
if ($LASTEXITCODE -ne 0) { throw 'Package metadata upload failed' }
& ssh $remote 'mkdir -p /home/wheeltec/wheeltec_ros2/src/wheeltec_yolo/sounds'
if ($LASTEXITCODE -ne 0) { throw 'Cannot create bundled sound directory' }
$sounds = Get-ChildItem -LiteralPath (Join-Path $packageRoot 'sounds') -Filter '*.wav' |
    ForEach-Object { $_.FullName }
& scp @sounds "${remote}:${target}/sounds/"
if ($LASTEXITCODE -ne 0) { throw 'Sound assets upload failed' }
Write-Host 'Upload complete. Stop old tasks, build wheeltec_yolo in the ROS2 container, then run bash tools/start_patrol.sh.'
