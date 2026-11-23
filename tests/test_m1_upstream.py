"""M1.1 source-lock checks run without cloning upstream or importing PyTorch."""
import ast
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "configs" / "m1_upstream.lock.json"
SPEC = importlib.util.spec_from_file_location("m1_checker", ROOT / "tools" / "check_m1_upstream.py")
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def test_upstream_lock_is_immutable_and_has_expected_tensor_contract():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert lock["schema_version"] == 1
    assert lock["lerobot"]["dataset_codebase_version"] == "v2.1"
    for repo in ("lerobot", "export_tools"):
        sha = lock[repo]["commit"]
        assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)
    a = lock["architecture"]
    assert a["image_shape"] == [1, 3, 224, 224]
    assert a["visual_feature_shape"] == [1, 128, 7, 7]
    assert a["action_chunk_shape"] == [1, 12, 2]
    assert a["n_action_steps"] == 1


def test_ast_can_detect_the_expected_init_attributes(tmp_path):
    file = tmp_path / "modeling.py"
    file.write_text(
        "class ACT:\n"
        "    def __init__(self):\n"
        "        if True:\n"
        "            self.backbone = object()\n"
        "        self.action_head = object()\n",
        encoding="utf-8",
    )
    classes = CHECK.module_classes(file)
    assert CHECK.required_instance_attributes(classes["ACT"]) == {"backbone", "action_head"}


def test_revision_check_fails_if_clone_is_absent(tmp_path):
    from pytest import raises
    with raises(RuntimeError, match="Missing"):
        CHECK.check_revision(tmp_path / "not_cloned", {
            "repository": "https://github.com/D-Robotics/lerobot",
            "commit": "0" * 40,
        })


def test_source_checker_detects_wrong_dataset_version(tmp_path):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    a, b = tmp_path / "lerobot", tmp_path / "tools"
    for path in (
        a / lock["lerobot"]["source_path"],
        a / lock["lerobot"]["configuration_path"],
        a / lock["lerobot"]["dataset_path"],
        b / lock["export_tools"]["source_path"],
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("", encoding="utf-8")
    (a / lock["lerobot"]["source_path"]).write_text(
        "class ACTPolicy: pass\nclass ACT:\n"
        "    def __init__(self):\n"
        + "".join(f"        self.{name} = None\n"
                  for name in lock["required_act_attributes"]),
        encoding="utf-8",
    )
    (a / lock["lerobot"]["configuration_path"]).write_text(
        "class ACTConfig:\n"
        + "".join(f"    {name}: int = 0\n"
                  for name in lock["required_config_fields"]),
        encoding="utf-8",
    )
    (a / lock["lerobot"]["dataset_path"]).write_text(
        "CODEBASE_VERSION = 'v3.0'\n", encoding="utf-8"
    )
    (b / lock["export_tools"]["source_path"]).write_text(
        "class BPU_ACTPolicy_VisionEncoder:\n    def forward(self): pass\n"
        "class BPU_ACTPolicy_TransformerLayers:\n    def forward(self): pass\n",
        encoding="utf-8",
    )
    import pytest
    with pytest.raises(RuntimeError, match="Dataset format expected"):
        CHECK.check_source(a, b, lock)
