param([string]$RobotHost = '192.168.0.100', [string]$RobotUser = 'wheeltec')
$ErrorActionPreference = 'Stop'
$packageRoot = Split-Path -Parent $PSScriptRoot
$remote = "${RobotUser}@${RobotHost}"
$target = '/home/wheeltec/wheeltec_ros2/src/wheeltec_yolo'
$modules = @('patrol_planner.py', 'object_lifecycle.py', 'dynamic_object_monitor.py', 'environment_monitor.py',
    'attack_controller.py', 'attack_ros.py', 'fast_monster_gate.py') |
    ForEach-Object { Join-Path $packageRoot "wheeltec_yolo\$_" }
& scp @modules "${remote}:${target}/wheeltec_yolo/"
if ($LASTEXITCODE -ne 0) { throw 'Module upload failed' }
$scripts = @('patrol_stack.py', 'semantic_map_bridge.py', 'semantic_nav_params.py',
    'make_patrol_nav_params.py', 'patch_backup_frame.py') |
    ForEach-Object { Join-Path $PSScriptRoot $_ }
& scp @scripts "${remote}:${target}/tools/"
if ($LASTEXITCODE -ne 0) { throw 'Tool upload failed' }
Write-Host 'Uploaded code. Existing stack JSON, map and Nav2 parameters were preserved. Stop tasks, build wheeltec_yolo, then restart start_patrol.sh.'
