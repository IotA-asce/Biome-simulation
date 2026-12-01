from biome_sim.app import notable_hero
from biome_sim.aquatic import AquaticLife
from biome_sim.birds import CoastalBirds, Flight
from biome_sim.habitat import Ground, Habitat
from biome_sim.life import STEP, LifeSimulation, Sex, Species
from biome_sim.render.models import life_geometry
from biome_sim.render.shorebirds import draw_coastal_birds
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import SEASON_LENGTH


def test_bird_dive_creates_expanding_splash_rings_that_expire() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=45, size=90.0))
    aquatic = AquaticLife(terrain, 2026)
    birds = CoastalBirds(terrain, aquatic, 2026)
    if not birds.colonies:
        return
    bird = birds.colonies[0].birds[0]
    bird.flight = Flight.DIVE
    water_pt = next(
        (x, z)
        for row in range(terrain.params.grid)
        for col in range(terrain.params.grid)
        for x, y, z in [terrain.vertex(row, col)]
        if y < -1.5
    )
    bird.position = (water_pt[0], 0.35, water_pt[1])
    bird.velocity = (0.0, -5.0, 0.0)
    birds._move(bird, (water_pt[0], -1.2, water_pt[1]), 0.125, 10.0, diving=True)
    assert birds.splashes, "Plunging into water should record a surface splash"

    during: dict[str, list] = {"body": [], "rock": [], "cone": [], "wing_left": [], "wing_right": []}
    draw_coastal_birds(during, birds, 10.25, 0.0)
    assert len(during["body"]) >= 14  # includes 10 foam ring + 4 spray droplets

    birds.step(0.125, 12.5, 0.9, 0.0)
    assert not birds.splashes


def test_seasonal_atmospherics_and_notable_hero_selection() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=33, size=64.0))
    cells = {(x, z): Ground(3.5, 0.1, 0.55) for x in range(-2, 3) for z in range(-2, 3)}
    habitat = Habitat(2.2, 0, cells, frozenset(), island_ids={c: 0 for c in cells})
    sim = LifeSimulation(habitat, 2026, populate=False)
    sim.focus = (0, 0)

    # Winter snow phase: sin(phase) == -1 -> t = SEASON_LENGTH * 0.75
    sim.ticks = round((SEASON_LENGTH * 0.75) / STEP)
    winter = life_geometry(sim, terrain, 0.0, underwater=False)
    # Autumn falling leaves: t = 94.3 -> autumn == 1.0, frost == 0.0
    sim.ticks = round(94.3 / STEP)
    autumn = life_geometry(sim, terrain, 0.0, underwater=False)
    # Warm night fireflies: t = 400.0 -> daylight < 0.45, frost == 0.0
    sim.ticks = round(400.0 / STEP)
    night = life_geometry(sim, terrain, 0.0, underwater=False)
    # Spring peak midday: t = 22.5 -> bright daylight, frost == 0.0, autumn == 0.0
    sim.ticks = round(22.5 / STEP)
    clear_day = life_geometry(sim, terrain, 0.0, underwater=False)
    assert len(winter["body"]) > len(clear_day["body"]) + 30
    assert len(autumn["rock"]) > len(clear_day["rock"]) + 15
    assert len(night["body"]) > len(clear_day["body"]) + 15

    common = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    legend = sim._add_animal(Species.WOLF, Sex.MALE, (1, 0), adult=True)
    legend.biography.milestones.append("crossed strait to island 2")
    legend.biography.offspring = 4
    assert notable_hero(sim) == legend
    assert common.id != legend.id
