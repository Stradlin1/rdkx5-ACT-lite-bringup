import csv
import io
import json
import sys
import types
from types import SimpleNamespace
from PIL import Image
from x5_act.rosbag_to_staging import export_bag
from x5_act.align import AlignmentConfig


def make_twist(vx,wz):
    return SimpleNamespace(linear=SimpleNamespace(x=vx),angular=SimpleNamespace(z=wz))


def test_two_pass_bag_export_without_real_ros2(monkeypatch, tmp_path):
    """Fake AnyReader validates extraction, serialization, timestamps and PNG output."""
    img_con = SimpleNamespace(id=1,topic='/ros_image/jpeg',msgtype='sensor_msgs/msg/CompressedImage')
    cmd_con = SimpleNamespace(id=2,topic='/cmd_vel',msgtype='geometry_msgs/msg/Twist')
    buff = io.BytesIO()
    Image.new('RGB',(400,200),(220,10,10)).save(buff,format='JPEG')
    img = SimpleNamespace(data=buff.getvalue())
    events = []
    for i in range(6):
        t=i*50_000_000
        events.append((img_con,t,img))
        events.append((cmd_con,t,make_twist(.1,.01*i)))
    events.sort(key=lambda e:(e[1],e[0].id))
    class FakeReader:
        def __init__(self, paths): self.connections=[img_con,cmd_con]
        def __enter__(self): return self
        def __exit__(self,*a): return False
        def messages(self, connections):
            ids={c.id for c in connections}
            for con,t,raw in events:
                if con.id in ids: yield con,t,raw
        def deserialize(self,raw,msgtype): return raw
    module=types.ModuleType('rosbags')
    highlevel=types.ModuleType('rosbags.highlevel')
    highlevel.AnyReader=FakeReader
    monkeypatch.setitem(sys.modules,'rosbags',module)
    monkeypatch.setitem(sys.modules,'rosbags.highlevel',highlevel)
    out=tmp_path/'episode_01'
    summary=export_bag(tmp_path/'bag',out,'/ros_image/jpeg','/cmd_vel',config=AlignmentConfig(fps=20))
    assert summary['aligned_samples']==6
    pngs=sorted((out/'frames').glob('*.png'))
    assert len(pngs)==6
    assert Image.open(pngs[0]).size == (224,224)
    with (out/'samples.csv').open(newline='') as f: rows=list(csv.DictReader(f))
    assert len(rows)==6
    assert float(rows[-1]['wz']) == .05
    assert json.loads((out/'summary.json').read_text())['fps']==20
