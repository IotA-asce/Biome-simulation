import pytest

from biome_sim.render.overview import map_position, map_region, world_position


def test_map_uses_the_same_coordinate_transform_for_markers_and_clicks() -> None:
    bounds = map_region((1200, 800))
    assert map_position(bounds, 220, -110, -110) == bounds.topleft
    assert map_position(bounds, 220, 110, 110) == (bounds.right - 1, bounds.bottom - 1)
    point = map_position(bounds, 220, -40.5, 95.25)
    assert world_position(bounds, 220, point) == pytest.approx((-40.5, 95.25))


def test_map_region_fits_narrow_and_short_windows() -> None:
    bounds = map_region((160, 240))
    assert bounds.width == bounds.height > 0
    assert bounds.left >= 0 and bounds.bottom < 240
    assert map_region((75, 180)).width == 0
