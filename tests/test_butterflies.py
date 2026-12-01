from collections import defaultdict

from biome_sim.habitat import Ground, Habitat
from biome_sim.pollination import Bloom, Flower, Pollination
from biome_sim.render.meadow import draw_meadow_models
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import daylight


def test_butterflies_flutter_over_open_flowers_by_day_and_rest_at_night() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells = {(x, 0): Ground(3.5, 0.1, 0.58) for x in range(3)}
    habitat = Habitat(2.2, 0.0, cells, frozenset())
    state = Pollination(habitat, 2026, frozenset(), populate=False)
    for cell in cells:
        state.flowers[cell] = Flower(Bloom.OPEN, 30.0)

    day_t = next(float(t) for t in range(1, 260) if daylight(float(t)) > 0.75)
    night_t = next(float(t) for t in range(1, 300) if daylight(float(t)) < 0.35)

    day_parts: dict[str, list] = defaultdict(list)
    draw_meadow_models(day_parts, state, terrain, day_t, 0.0)
    assert len(day_parts["wing_left"]) == 3
    assert len(day_parts["wing_right"]) == 3

    night_parts: dict[str, list] = defaultdict(list)
    draw_meadow_models(night_parts, state, terrain, night_t, 0.0)
    assert not night_parts["wing_left"]
    assert not night_parts["wing_right"]
