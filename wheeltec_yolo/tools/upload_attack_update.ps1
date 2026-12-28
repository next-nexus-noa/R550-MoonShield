param([string]$RobotHost = '192.168.0.100', [string]$RobotUser = 'wheeltec')
$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$modules = @('patrol_planner.py', 'attack_controller.py', 'attack_ros.py', 'observation_planner.py',
    'fast_monster_gate.py', 'object_lifecycle.py', 'dynamic_object_monitor.py', 'semantic_registry.py') |
    ForEach-Object { Join-Path $packageRoot "wheeltec_yolo\$_" }
& scp @modules "${RobotUser}@${RobotHost}:/home/wheeltec/wheeltec_ros2/src/wheeltec_yolo/wheeltec_yolo/"
if ($LASTEXITCODE -ne 0) { throw 'Attack update upload failed' }
& scp (Join-Path $PSScriptRoot 'semantic_map_bridge.py') "${RobotUser}@${RobotHost}:/home/wheeltec/wheeltec_ros2/src/wheeltec_yolo/tools/"
if ($LASTEXITCODE -ne 0) { throw 'Semantic map bridge upload failed' }
Write-Host 'Uploaded attack modules. Stop tasks, build wheeltec_yolo, source install/setup.bash, then use the existing start_patrol.sh.'
