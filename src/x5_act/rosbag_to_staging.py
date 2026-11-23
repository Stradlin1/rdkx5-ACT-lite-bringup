"""ROS 2 bag (MCAP / SQLite3) to lossless configurable-FPS staging episodes.

Two passes: timestamp/commands only, then decode only chosen video frames.
Each bag should represent ONE intentional demonstration episode.
"""
from __future__ import annotations
import argparse
import csv
import io
import json
import shutil
from pathlib import Path
from collections import defaultdict
from PIL import Image
import numpy as np

from .align import AlignmentConfig, TimedControl, align_episode
from .preprocess import rgb_square


def decode_ros_image(msg, msgtype: str) -> Image.Image:
    """Support sensor_msgs/msg/CompressedImage and Image (no vendor hbmem)."""
    if msgtype == "sensor_msgs/msg/CompressedImage":
        with Image.open(io.BytesIO(bytes(msg.data))) as im:
            return im.convert("RGB")
    if msgtype != "sensor_msgs/msg/Image":
        raise TypeError(f"Unsupported image type: {msgtype}; republish as sensor_msgs/CompressedImage")
    encoding = str(msg.encoding).lower()
    h, w, step = int(msg.height), int(msg.width), int(msg.step)
    channels = {"rgb8": 3, "bgr8": 3, "mono8": 1}.get(encoding)
    if channels is None:
        raise TypeError(f"Unsupported image encoding {encoding!r}; use rgb8/bgr8/mono8")
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if raw.size < h * step or step < w * channels:
        raise ValueError("Incomplete ROS image buffer or invalid row stride")
    pixels = raw[:h*step].reshape(h, step)[:, : w * channels].reshape(h, w, channels)
    if encoding == "mono8":
        return Image.fromarray(pixels[:, :, 0].copy(), mode="L").convert("RGB")
    if encoding == "bgr8":
        pixels = pixels[:, :, ::-1]
    return Image.fromarray(np.ascontiguousarray(pixels), mode="RGB")


def parse_twist(msg, msgtype: str, t_ns: int) -> TimedControl:
    if msgtype == "geometry_msgs/msg/Twist":
        twist = msg
    elif msgtype == "geometry_msgs/msg/TwistStamped":
        twist = msg.twist
    else:
        raise TypeError(f"Expected Twist/TwistStamped, got {msgtype}")
    return TimedControl(t_ns, float(twist.linear.x), float(twist.angular.z))


def parse_odom(msg, msgtype: str, t_ns: int) -> TimedControl:
    if msgtype != "nav_msgs/msg/Odometry":
        raise TypeError(f"Expected nav_msgs/msg/Odometry, got {msgtype}")
    return TimedControl(t_ns, float(msg.twist.twist.linear.x), float(msg.twist.twist.angular.z))


def _distinct_append(values, item):
    """Drop exact timestamp duplicates from a topic (ROS bridge may replay)."""
    if not values or values[-1].t_ns < item.t_ns:
        values.append(item)
    elif values[-1].t_ns > item.t_ns:
        raise ValueError("Topic time went backwards inside a bag; split the episode")


def export_bag(
    bag: Path, destination: Path, image_topic: str, command_topic: str,
    odom_topic: str | None = None, config: AlignmentConfig = AlignmentConfig(),
    overwrite: bool = False,
) -> dict:
    try:
        from rosbags.highlevel import AnyReader
    except ImportError as exc:
        raise RuntimeError("Install `pip install -e .` on the PC (rosbags required)") from exc

    if destination.exists() and any(destination.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Destination is not empty: {destination}; use a new episode path")
        allowed = {"frames", "samples.csv", "summary.json"}
        found = {x.name for x in destination.iterdir()}
        if not found.issubset(allowed):
            raise FileExistsError(f"Refuse overwrite with unknown files in {destination}: {found - allowed}")
        for name in found:
            path = destination / name
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
    destination.mkdir(parents=True, exist_ok=True)
    frames_dir = destination / "frames"
    frames_dir.mkdir(exist_ok=True)
    with AnyReader([bag]) as reader:
        topic_to_con = {c.topic: c for c in reader.connections}
        mandatory = [image_topic, command_topic]
        if config.state_mode == "odom":
            if not odom_topic:
                raise ValueError("--state-mode odom requires --odom-topic")
            mandatory.append(odom_topic)
        missing = [x for x in mandatory if x not in topic_to_con]
        if missing:
            raise ValueError(f"Topics absent from bag: {missing}; found={sorted(topic_to_con)}")
        img_con, cmd_con = topic_to_con[image_topic], topic_to_con[command_topic]
        odom_con = topic_to_con.get(odom_topic) if odom_topic else None
        image_types = {"sensor_msgs/msg/CompressedImage", "sensor_msgs/msg/Image"}
        if img_con.msgtype not in image_types:
            raise TypeError(f"Camera topic {image_topic} has type {img_con.msgtype}; need sensor_msgs Image/CompressedImage")
        selected = [img_con, cmd_con] + ([odom_con] if odom_con else [])
        # First pass: only read image timestamps. This avoids a compressed-video RAM cache.
        image_ts: list[int] = []
        cmd_events: list[TimedControl] = []
        odom_events: list[TimedControl] = []
        for con, t_ns, raw in reader.messages(connections=selected):
            if con.id == img_con.id:
                if not image_ts or t_ns > image_ts[-1]:
                    image_ts.append(t_ns)
                elif t_ns < image_ts[-1]:
                    raise ValueError("Camera timestamps reset; split recording")
            elif con.id == cmd_con.id:
                msg = reader.deserialize(raw, con.msgtype)
                _distinct_append(cmd_events, parse_twist(msg, con.msgtype, t_ns))
            elif odom_con is not None and con.id == odom_con.id:
                msg = reader.deserialize(raw, con.msgtype)
                _distinct_append(odom_events, parse_odom(msg, con.msgtype, t_ns))
        samples, summary = align_episode(image_ts, cmd_events, odom_events, config)
        if not samples:
            raise RuntimeError(f"No aligned samples. Check timestamps and max-age parameters: {summary}")
        # Second pass: decode only selected compressed frames, once for duplicates.
        requests: dict[int, list[int]] = defaultdict(list)
        for out_idx, sample in enumerate(samples):
            requests[sample.image_index].append(out_idx)
        produced: set[int] = set()
        image_idx = 0
        # Pass-2 index must count unique timestamps exactly as pass 1 did.
        last_unique_ts = None
        for con, t_ns, raw in reader.messages(connections=[img_con]):
            if t_ns == last_unique_ts:
                continue
            last_unique_ts = t_ns
            if image_idx in requests:
                msg = reader.deserialize(raw, con.msgtype)
                normalized = rgb_square(decode_ros_image(msg, con.msgtype), 224)
                buffer = io.BytesIO()
                normalized.save(buffer, format="PNG", optimize=False)
                png_bytes = buffer.getvalue()
                for sample_idx in requests[image_idx]:
                    path = frames_dir / f"{sample_idx:06d}.png"
                    path.write_bytes(png_bytes)
                    produced.add(sample_idx)
                if len(produced) == len(samples):
                    break
            image_idx += 1
    if len(produced) != len(samples):
        raise RuntimeError(f"Only wrote {len(produced)}/{len(samples)} frames: bag was truncated")
    fieldnames = ["image", "t_ns", "image_t_ns", "cmd_t_ns", "vx", "wz",
                  "state_vx", "state_wz", "state_t_ns"]
    with (destination / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, s in enumerate(samples):
            writer.writerow(s.as_row(f"frames/{i:06d}.png"))
    gaps = np.diff(np.array(image_ts, dtype=np.int64)) / 1e6
    summary.update({
        "bag": str(bag), "image_topic": image_topic, "image_type": img_con.msgtype,
        "command_topic": command_topic, "odom_topic": odom_topic,
        "source_image_count": len(image_ts), "source_command_count": len(cmd_events),
        "source_odom_count": len(odom_events),
        "source_image_gap_p95_ms": float(np.percentile(gaps, 95)) if gaps.size else None,
        "image_transform": "RGB EXIF transpose + aspect-preserving black letterbox 224x224 + PNG",
        "timestamp_basis": "rosbag receive time (nanoseconds)",
        "action_units": ["m/s", "rad/s"],
    })
    (destination / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bag", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--image-topic", default="/ros_image/jpeg")
    p.add_argument("--cmd-topic", default="/cmd_vel")
    p.add_argument("--odom-topic", default="/odom")
    p.add_argument("--fps", type=int, default=30, help="Target dataset FPS, e.g. 20, 25 or 30; original bag recording is not modified")
    p.add_argument("--max-image-skew-ms", type=float, default=25)
    p.add_argument("--max-command-age-ms", type=float, default=200)
    p.add_argument("--action-lead-ms", type=float, default=0)
    p.add_argument("--state-mode", choices=["zeros", "odom"], default="zeros")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    cfg = AlignmentConfig(a.fps, a.max_image_skew_ms, a.max_command_age_ms,
                          action_lead_ms=a.action_lead_ms, state_mode=a.state_mode)
    result = export_bag(a.bag, a.out, a.image_topic, a.cmd_topic, a.odom_topic, cfg, a.overwrite)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
