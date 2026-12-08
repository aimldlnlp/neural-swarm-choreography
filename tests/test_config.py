from dataclasses import replace
from pathlib import Path

import pytest

from hive.config import load_world_config


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "simulation.toml"


def test_proposed_config_and_timing():
    config = load_world_config(CONFIG)
    assert config.agent_count == 16
    assert config.control_timestep_s / config.physics_timestep_s == 4


@pytest.mark.parametrize("changes", [
    {"schema_version": 2}, {"agent_count": True}, {"agent_count": 0},
    {"neighbor_count": 1.5}, {"max_force_n": float("nan")},
    {"physics_timestep_s": 0}, {"control_timestep_s": 0.021},
    {"control_timestep_s": 0.001}, {"agent_radius_m": 5},
])
def test_invalid_settings_are_rejected(changes):
    with pytest.raises(ValueError):
        replace(load_world_config(CONFIG), **changes)


def test_unknown_fields_are_rejected(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(CONFIG.read_text(encoding="utf-8") + "unexpected = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid configuration fields"):
        load_world_config(path)
