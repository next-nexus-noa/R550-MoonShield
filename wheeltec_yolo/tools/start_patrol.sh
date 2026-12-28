#!/usr/bin/env bash
# Run inside the robot's ROS2 container. One terminal; Ctrl+C stops this stack.
set -e
PATROL_TOOL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
source /home/wheeltec/wheeltec_ros2/install/setup.bash
exec python3 "$PATROL_TOOL_DIR/patrol_stack.py" "$@"
