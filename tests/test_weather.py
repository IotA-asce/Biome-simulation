from math import sin, tau

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import (
    SEASON_LENGTH,
    STEP,
    CarrotPatch,
    CarrotStage,
    LifeSimulation,
    Sex,
    Species,
)
from biome_sim.weather import Condition, Weather


def test_weather_is_seeded_and_visits_wet_and_dry_periods() -> None:
    first, replay = Weather(2026), Weather(2026)
    observed = set()
    for tick in range(1, 2500):
        warmth = 0.57 + 0.32 * sin(tick * STEP * tau / SEASON_LENGTH)
        first.step(STEP, warmth)
        replay.step(STEP, warmth)
        observed.add(first.condition)
        assert (first.condition, first.remaining, first.moisture_delta) == (
            replay.condition,
            replay.remaining,
            replay.moisture_delta,
        )
        assert 0 <= first.rain <= 1 and 0 <= first.dry <= 1
    assert observed == set(Condition)


def test_wet_soil_stays_moist_when_rain_stops_and_then_drains() -> None:
    weather = Weather(3)
    weather.condition, weather.remaining = Condition.RAIN, 200
    for _ in range(200):
        weather.step(STEP, 0.5)
    wet = weather.moisture_delta
    assert wet > 0.13 and weather.warmth_delta < 0
    weather.condition = Condition.CLEAR
    for _ in range(40):
        weather.step(STEP, 0.5)
    assert 0 < weather.rain < 0.2
    assert 0.06 < weather.moisture_delta < wet


def test_rain_enables_germination_and_dry_weather_increases_thirst() -> None:
    cell = (0, 0)
    habitat = Habitat(2.2, 0, {cell: Ground(2, 0.1, 0.27)}, frozenset())
    wet, dry = [LifeSimulation(habitat, 12, populate=False) for _ in range(2)]
    for sim, kind in ((wet, Condition.RAIN), (dry, Condition.DRY)):
        sim.plants[cell] = CarrotPatch()
        sim.weather.condition, sim.weather.remaining = kind, 30
        fox = sim._add_animal(Species.FOX, Sex.FEMALE, cell, adult=True)
        fox.thirst = 0.2
        for _ in range(100):
            sim.step()
    assert wet.plants[cell].stage == CarrotStage.GROWING
    assert dry.plants[cell].stage == CarrotStage.SEED
    assert dry.animals[1].thirst > wet.animals[1].thirst + 0.02


def test_named_seasons_follow_the_existing_temperature_cycle() -> None:
    from biome_sim.weather import SEASON_LENGTH, Season, season_at

    assert tuple(season_at(i * SEASON_LENGTH / 4) for i in range(4)) == tuple(Season)
    assert season_at(SEASON_LENGTH) == Season.SPRING
    assert season_at(3 * SEASON_LENGTH / 4 + SEASON_LENGTH) == Season.WINTER
