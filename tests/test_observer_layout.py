import pygame

from biome_sim.render.observer import control_at, toolbar_layout
from biome_sim.render.overview import map_region


def test_toolbar_wraps_and_the_map_remains_clear_at_narrow_width() -> None:
    window = (365, 520)
    toolbar = toolbar_layout(window)
    assert len({rect.y for _, _, rect in toolbar}) == 3
    viewport = pygame.Rect((0, 0), window)
    for key, _, rect in toolbar:
        assert viewport.contains(rect)
        assert control_at(toolbar, rect.center) == key
    top = toolbar[0][2].top
    map_bounds = map_region(window, max(94, window[1] - top + 43))
    assert map_bounds.bottom + 33 < top
    assert control_at(toolbar, map_bounds.center) is None
