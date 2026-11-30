import json

import pytest

from biome_sim.habitat import Habitat
from biome_sim.life import LifeSimulation
from biome_sim.replay import advance_to, report, ticks_at


def test_replay_preserves_ticks_and_state_across_batches() -> None:
    habitat = Habitat(2.2, 0, {}, frozenset())
    fresh = LifeSimulation(habitat, 2026, populate=False)
    staged = LifeSimulation(habitat, 2026, populate=False)
    assert advance_to(fresh, 1880)
    assert advance_to(staged, 137) and advance_to(staged, 1880)
    fresh_report = json.loads(json.dumps(report(fresh, 2026)))
    assert fresh_report == report(staged, 2026)
    assert fresh_report["simulation_seconds"] == 235
    assert fresh_report["animals"]["fox"]["living"] == 0


def test_replay_can_cancel_between_batches() -> None:
    life = LifeSimulation(Habitat(2.2, 0, {}, frozenset()), 1, populate=False)
    checks = iter((True, False))
    assert not advance_to(life, 300, lambda: next(checks))
    assert 0 < life.ticks < 300
    assert advance_to(life, 300)
    with pytest.raises(ValueError):
        advance_to(life, 299)


@pytest.mark.parametrize("value", ("-1", "inf", "nan", "1e308", "bad"))
def test_replay_rejects_invalid_times(value: str) -> None:
    with pytest.raises(ValueError):
        ticks_at(value)


def test_requested_seconds_fall_on_the_previous_tick() -> None:
    assert ticks_at("17.1249") == 136
    assert ticks_at("17.125") == 137
