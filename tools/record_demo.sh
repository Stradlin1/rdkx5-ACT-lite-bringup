#!/bin/sh
# On-board capture after joystick teleop, camera and MCU safety are confirmed.
# Each command produces ONE demonstration episode. Ctrl-C to end one episode.
set -eu
if [ "$#" -ne 1 ]; then
  echo "Usage: sh tools/record_demo.sh demo_001" >&2
  exit 2
fi
name=$1
case "$name" in *[!a-zA-Z0-9_-]*|'') echo "Use a simple episode name" >&2; exit 2;; esac
base=${ACT_BAG_DIR:-/root/bags}
mkdir -p "$base"
# /odom optional; specify only topics that exist. Example by default:
ros2 bag record -o "$base/act_$name" /ros_image/jpeg /cmd_vel
