#!/usr/bin/env bash
set -e
MAPPING_TOOL_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/humble/setup.bash
source /home/wheeltec/wheeltec_ros2/install/setup.bash
exec python3 "$MAPPING_TOOL_DIR/mapping_stack.py" "$@"
