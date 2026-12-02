from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace

import pygame

from biome_sim.habitat import Ground, Habitat
from biome_sim.rainwater import Basin, RainPools
from biome_sim.render.frogs import draw_frogs
from biome_sim.render.life import coexistence_count, draw_life_hud
from biome_sim.replay import build_world
from biome_sim.wetlands import WetlandFrogs


def test_wetland_lily_pads_and_seasonal_lotus_blossoms() -> None:
    cell = (0, 0)
    habitat = Habitat(2.2, 0.0, {cell: Ground(2.0, 0.1, 0.43)}, frozenset())
    pools = RainPools(habitat, None)
    basin = Basin(2.0, 0.50, (), fill=0.88)  # water_surface = 2.50 > 2.0
    pools.basins[cell] = basin
    wetlands = WetlandFrogs(habitat, pools, 93)
    flat_terrain = SimpleNamespace(surface_height=lambda _x, _z: 2.0)

    summer: dict[str, list] = defaultdict(list)
    draw_frogs(summer, wetlands, flat_terrain, time=45.0, elapsed=0.0)
    assert len(summer["rock"]) >= 6  # 6 emerald lily pads
    assert len(summer["body"]) > 0  # frogs + summer lotus blossoms

    winter: dict[str, list] = defaultdict(list)
    draw_frogs(winter, wetlands, flat_terrain, time=135.0, elapsed=0.0)
    assert len(winter["rock"]) >= 6
    assert len(summer["body"]) > len(winter["body"])  # lotus blossoms bloom only in warm seasons

    basin.fill = 0.05
    dried: dict[str, list] = defaultdict(list)
    draw_frogs(dried, wetlands, flat_terrain, time=45.0, elapsed=0.0)
    assert len(dried["rock"]) < len(summer["rock"])


def test_coexistence_count_and_ambient_hud_modes(monkeypatch) -> None:
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    pygame.display.init()
    pygame.font.init()
    try:
        _, sim = build_world(2026)
        assert coexistence_count(sim) == (8, 8)
        screen = pygame.Surface((1280, 720), pygame.SRCALPHA)
        font = pygame.font.SysFont(None, 22)
        draw_life_hud(
            screen,
            font,
            sim,
            2026,
            1,
            False,
            None,
            False,
            60.0,
            show_metrics=False,
            show_details=True,
        )
        assert screen.get_at((24, 24)).a > 0
        assert screen.get_at((24, 260)).a == 0  # compact top-left pill only
    finally:
        pygame.quit()
