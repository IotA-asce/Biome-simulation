from __future__ import annotations

from array import array
from math import sin, tau
from pathlib import Path

import pygame

from biome_sim.app import export_live_chronicle
from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation
from biome_sim.render.observer import GUIDE
from biome_sim.replay import build_world
from biome_sim.soundscape import Soundscape, pcm
from biome_sim.weather import SEASON_LENGTH, daylight


def test_ch7_new_pcm_sounds_are_stereo_and_non_clipping() -> None:
    for label, duration in (("surf", 6.0), ("crickets", 3.0), ("songbird", 0.56)):
        samples = array("h")
        samples.frombytes(pcm(label, 22050, 2))
        assert len(samples) == 2 * round(duration * 22050)
        assert samples[::2] == samples[1::2]
        peak = max(abs(v) for v in samples)
        assert 500 < peak < 23000


def test_soundscape_activates_surf_crickets_and_songbird(monkeypatch) -> None:
    monkeypatch.setenv("SDL_AUDIODRIVER", "dummy")
    audio = Soundscape()
    try:
        habitat = Habitat(
            2.2,
            0.0,
            {(0, 0): Ground(2.0, 0.1, 0.55), (1, 0): Ground(2.0, 0.1, 0.55)},
            frozenset(),
        )
        sim = LifeSimulation(habitat, 2026, populate=False)
        sim.weather.rain = 0.0

        # Clear warm night -> surf near ocean edge & active crickets
        night_t = next(
            float(t)
            for t in range(1, 600)
            if daylight(float(t)) < 0.20
            and max(0.0, -sin(tau * float(t) / SEASON_LENGTH) - 0.58) / 0.42 < 0.15
        )
        sim.ticks = round(night_t / STEP)
        audio.update(sim, (0.0, 2.5, 0.0), None, following=False, paused=False, speed=1)
        assert audio.channels["surf"].get_volume() > 0.0
        assert audio.channels["crickets"].get_volume() > 0.0

        # Bright clear morning -> songbird triggers & crickets fade out
        day_t = next(
            float(t)
            for t in range(1, 600)
            if daylight(float(t)) > 0.72
            and max(0.0, -sin(tau * float(t) / SEASON_LENGTH) - 0.58) / 0.42 < 0.25
        )
        sim.ticks = round(day_t / STEP)
        audio.update(sim, (0.0, 2.5, 0.0), None, following=False, paused=False, speed=1)
        assert audio.channels["crickets"].get_volume() == 0.0
        assert audio.channels["songbird"].get_busy()

        audio.toggle()
        audio.update(sim, (0.0, 2.5, 0.0), None, following=False, paused=False, speed=1)
        assert all(ch.get_volume() == 0.0 for ch in audio.channels.values())
    finally:
        pygame.mixer.quit()


def test_export_live_chronicle_and_guide_shortcut(tmp_path: Path) -> None:
    _, sim = build_world(2026)
    sim.ticks = round(10.0 / STEP)
    out = export_live_chronicle(sim, 2026, tmp_path)
    assert out.exists() and out.name == "chronicle_seed2026_10s.md"
    text = out.read_text(encoding="utf-8")
    assert "# Island Chronicle" in text
    assert "## Ecological Snapshot" in text
    assert "## Named Landmarks" in text
    assert any(keys == "Q / F9" for keys, _ in GUIDE)
