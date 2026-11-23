#!/bin/sh
# Run ON THE RDK X5. READ ONLY: prints system state and ROS 2 topic metadata.
set -u
printf '\n=== Date / kernel / architecture ===\n'
date -Is 2>/dev/null || date
uname -a
printf '\n=== OS ===\n'
cat /etc/os-release 2>/dev/null | head -8 || true
printf '\n=== Memory ===\n'
free -h 2>/dev/null || true
printf '\n=== Storage ===\n'
df -h / /root 2>/dev/null || true
printf '\n=== Python / runtime ===\n'
python3 -V 2>/dev/null || true
python3 -c 'import importlib.util; print("onnxruntime:", bool(importlib.util.find_spec("onnxruntime"))); print("hobot_dnn:", bool(importlib.util.find_spec("hobot_dnn")))' 2>/dev/null || true
printf '\n=== ROS 2 (source if necessary) ===\n'
if [ -f /opt/ros/humble/setup.sh ]; then
  . /opt/ros/humble/setup.sh
fi
if command -v ros2 >/dev/null 2>&1; then
  ros2 topic list 2>/dev/null || true
  for topic in /ros_image/jpeg /cmd_vel /odom /joy; do
    printf '\n-- %s --\n' "$topic"
    ros2 topic type "$topic" 2>/dev/null || true
  done
else
  echo 'ros2 CLI not available; source your ROS installation.'
fi
printf '\n=== Camera device ===\n'
ls -l /dev/video* 2>/dev/null || true
printf '\n=== IP addresses ===\n'
ip -brief address 2>/dev/null || true
printf '\nProbe complete; no system settings changed.\n'
