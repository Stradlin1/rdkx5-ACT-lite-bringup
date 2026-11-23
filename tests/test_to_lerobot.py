import csv
import json
from pathlib import Path
from PIL import Image
from x5_act import to_lerobot


class FakeDataset:
    def __init__(self, root, fps, features):
        self.root=Path(root)
        self.fps=fps
        self.features=features
        self.episodes=[]
        self.current=[]
        self.root.mkdir(parents=True)
    @classmethod
    def create(cls, **kw):
        return cls(kw['root'], kw['fps'], kw['features'])
    def add_frame(self, data):
        self.current.append(data)
    def save_episode(self):
        self.episodes.append(self.current)
        self.current=[]
    def finalize(self):
        (self.root / 'meta').mkdir(exist_ok=True)
        (self.root/'meta'/'info.json').write_text(json.dumps({'codebase_version':'v2.1'}))


def test_staging_to_lerobot_contract(monkeypatch, tmp_path):
    monkeypatch.setattr(to_lerobot, '_load_v21_class', lambda: FakeDataset)
    staging=tmp_path/'staging'/'episode_001'
    (staging/'frames').mkdir(parents=True)
    Image.new('RGB',(224,224)).save(staging/'frames'/'000000.png')
    (staging/'summary.json').write_text(json.dumps({'fps':20,'action_lead_ms':0}))
    with (staging/'samples.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=['t_ns','image','vx','wz','state_vx','state_wz'])
        w.writeheader()
        w.writerow(dict(t_ns='0',image='frames/000000.png',vx='0.1',wz='-0.2',state_vx='0',state_wz='0'))
    out=tmp_path/'converted'
    to_lerobot.convert(staging.parent, out, 'local/test', min_segment_frames=1)
    assert (out/'meta'/'info.json').exists()


def test_splits_missing_ticks_into_separate_episodes():
    rows = [{'t_ns':str(t)} for t in [0,50_000_000,150_000_000,200_000_000]]
    groups = to_lerobot.continuous_segments(rows, fps=20)
    assert [len(g) for g in groups] == [2,2]
    assert [int(g[0]['t_ns']) for g in groups] == [0,150_000_000]


def test_reject_non_monotonic_csv():
    from pytest import raises
    rows = [{'t_ns':str(t)} for t in [0,50_000_000,50_000_000]]
    with raises(ValueError, match='Non-increasing'):
        to_lerobot.continuous_segments(rows, fps=20)
