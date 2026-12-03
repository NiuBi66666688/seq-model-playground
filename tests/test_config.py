"""The stdlib YAML fallback must agree with PyYAML on the real config."""
import os

import pytest

from sequencelab.config import load_config, parse_minimal_yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(HERE, "configs", "demo.yaml")


def test_fallback_parser_matches_pyyaml():
    yaml = pytest.importorskip("yaml")
    text = open(CONFIG, encoding="utf-8").read()
    assert parse_minimal_yaml(text) == yaml.safe_load(text)


def test_config_has_the_fields_the_trainer_needs():
    cfg = load_config(CONFIG)
    for key in ("cv", "synthetic", "experiments", "out_dir"):
        assert key in cfg
    ids = [e["id"] for e in cfg["experiments"]]
    assert cfg["reference_experiment"] in ids
    assert len(ids) == len(set(ids))


def test_fallback_parses_inline_lists_and_nested_maps():
    text = "a:\n  b: 1\n  c: [x, y]\nd:\n  - id: one\n    k: 2\n"
    assert parse_minimal_yaml(text) == {"a": {"b": 1, "c": ["x", "y"]}, "d": [{"id": "one", "k": 2}]}
