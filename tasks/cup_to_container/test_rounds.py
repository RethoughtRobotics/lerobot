"""Tests of rounds.py: python -m pytest tasks/cup_to_container/test_rounds.py"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from rounds import Source, decay_points, mix, plan  # noqa: E402

SHA = "0" * 40
FRAMES = {"u/base": 24413, "u/ood20": 6980, "u/fallen20": 8579, "u/fallen50": 21500}
RECIPE = {"new_share": 0.25, "min_passes": 15, "batch_size": 96, "lr": 3e-4, "warmup": 250, "decay_steps": 500}


def config(*news):
    return {"recipe": RECIPE, "base": f"u/base@{SHA}",
            "rounds": [{"new": f"{n}@{SHA}", "init": f"init{i}"} for i, n in enumerate(news, 1)]}


def count(source):
    return FRAMES[source.repo]


def test_round_two_replays_base_and_round_one_and_upweights_the_new_data_to_its_share():
    p = plan(config("u/ood20", "u/fallen20"), count=count)
    assert [s.repo for s in p.replay] == ["u/base", "u/ood20"] and p.new.repo == "u/fallen20"
    assert p.replay_frames == 31393 and p.init == "init2"
    assert p.weight == pytest.approx(1.22, abs=0.001)
    assert p.new_share == pytest.approx(0.25, abs=0.001)
    assert p.replay_passes >= 15 and p.new_passes == pytest.approx(p.weight * p.replay_passes)


def test_new_data_already_a_large_share_is_sampled_per_frame():
    p = plan(config("u/ood20", "u/fallen50"), count=count)
    assert p.weight == 1.0 and p.new_share > 0.25
    assert p.new_passes == pytest.approx(p.replay_passes) and p.replay_passes >= 15


def test_steps_give_every_dataset_the_minimum_passes():
    weight, steps = mix(31393, 8579, 0.25, 15, 96)
    assert steps % 100 == 0
    assert steps * 96 / (31393 + weight * 8579) >= 15 > (steps - 100) * 96 / (31393 + weight * 8579)


def test_round_one_replays_only_the_base():
    p = plan(config("u/ood20", "u/fallen20"), index=1, count=count)
    assert [s.repo for s in p.replay] == ["u/base"] and p.new.repo == "u/ood20" and p.init == "init1"


def test_decay_points_are_a_fifth_half_and_end():
    assert decay_points(5000) == [1000, 2500, 5000]


def test_datasets_must_be_pinned_and_rounds_must_exist():
    with pytest.raises(ValueError):
        Source.parse("u/base")
    with pytest.raises(ValueError):
        plan(config("u/ood20"), index=2, count=count)
