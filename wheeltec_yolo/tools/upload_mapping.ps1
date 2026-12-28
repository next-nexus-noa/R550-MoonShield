param([string]$RobotHost = '192.168.0.100', [string]$RobotUser = 'wheeltec')
$ErrorActionPreference = 'Stop'
$remote = "${RobotUser}@${RobotHost}"
$files = @('start_mapping.sh', 'mapping_stack.py', 'mapping_frontiers.launch.py',
    'safe_explorer.py', 'exploration_safety.py', 'patrol_stack.py',
    'make_patrol_nav_params.py', 'patch_backup_frame.py') |
    ForEach-Object { Join-Path $PSScriptRoot $_ }
& scp @files "${remote}:/home/wheeltec/wheeltec_ros2/src/wheeltec_yolo/tools/"
if ($LASTEXITCODE -ne 0) { throw 'Mapping tool upload failed' }
Write-Host 'Uploaded. No colcon build required. Run bash tools/start_mapping.sh MAP_NAME WIDTH HEIGHT in the ROS2 container.'
