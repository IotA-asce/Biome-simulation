from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation
from biome_sim.replay import advance_to, build_world, report
from biome_sim.story import (
    _FOX_NAMES,
    _RABBIT_NAMES,
    _WOLF_NAMES,
    EventKind,
    LandmarkMap,
    character_name,
    clan_name,
    format_story_saga,
)


def test_character_and_clan_names_are_unique_and_deterministic() -> None:
    assert len(set(_WOLF_NAMES)) == 32
    assert len(set(_FOX_NAMES)) == 32
    assert len(set(_RABBIT_NAMES)) == 32
    assert character_name(2026, 7, "wolf") == character_name(2026, 7, "wolf")
    assert character_name(2026, 7, "fox") in _FOX_NAMES
    assert clan_name(2026, 3, "rabbit") == clan_name(2026, 3, "rabbit")


def test_landmark_map_handles_synthetic_and_continent_worlds() -> None:
    empty_hab = Habitat(2.2, 0.0, {(0, 0): Ground(2.0, 0.1, 0.5, ())}, frozenset())
    fallback = LandmarkMap.from_world(None, empty_hab, 2026)
    assert fallback.landmarks == ()
    assert fallback.describe(0.0, 0.0, 0) == "on the island"
    assert fallback.describe(0.0, 0.0, 2) == "on Outer Isle 3"

    terrain, sim = build_world(2026)
    kinds = {lm.kind for lm in sim.landmarks.landmarks}
    assert {"peak", "river", "meadow"} <= kinds


def test_seeded_story_events_replay_identically_and_cli_prints_saga() -> None:
    _, first = build_world(2026)
    _, second = build_world(2026)
    advance_to(first, round(300.0 / STEP))
    advance_to(second, round(300.0 / STEP))

    assert first.animals == second.animals
    assert list(first.story.events) == list(second.story.events)
    assert len(first.story.events) >= 10
    kinds = {ev.kind for ev in first.story.events}
    assert EventKind.FIRST_HUNT in kinds or EventKind.BIRTH in kinds
    assert any(ev.location.startswith(("below ", "near ", "in ", "on ")) for ev in first.story.events)

    data = report(first, 2026)
    assert data["story_events"]
    assert data["landmarks"]
    assert data["clans"] and "clan_name" in data["clans"][0]

    saga = format_story_saga(first, 2026)
    assert "Protagonist:" in saga
    assert "Landmarks:" in saga

    repo = Path(__file__).resolve().parent.parent
    out = subprocess.check_output(
        [sys.executable, "main.py", "--seed", "2026", "--at", "300", "--story"],
        cwd=repo,
        text=True,
    )
    assert "Protagonist:" in out
    assert "Chronicle:" in out
