from collections import Counter

import pytest

from biome_sim.habitat import Ground, Habitat
from biome_sim.life import (
    RULES,
    STEP,
    Action,
    CarrotPatch,
    CarrotStage,
    Death,
    LifeSimulation,
    Sex,
    Species,
)
from biome_sim.terrain.terrain import Terrain, TerrainParams


def line_habitat(length: int = 1, *, water: bool = False) -> Habitat:
    land = {
        (x, 0): Ground(
            3.0, 0.10, 0.56, tuple((n, 0) for n in (x - 1, x + 1) if 0 <= n < length)
        )
        for x in range(length)
    }
    return Habitat(
        step=2.2,
        origin=0.0,
        land=land,
        freshwater=frozenset({(length - 1, 0)} if water else ()),
    )


def advance(sim: LifeSimulation, seconds: float) -> None:
    for _ in range(round(seconds / STEP)):
        sim.step()


def test_carrots_need_suitable_moisture_and_warmth_and_rot_after_ripening() -> None:
    patch = CarrotPatch()
    for _ in range(300):
        patch.advance(0.27, 0.7)
        patch.advance(0.6, 0.12)
    assert patch.stage == CarrotStage.SEED
    assert not patch.harvest(8)

    patch.advance(0.6, 0.65)
    assert patch.stage == CarrotStage.GROWING
    for _ in range(100):
        patch.advance(0.98, 0.7)
    assert patch.progress == 0
    assert not patch.harvest(8)

    for _ in range(round(18 / STEP)):
        patch.advance(0.6, 0.7)
    assert patch.stage == CarrotStage.RIPE
    rot_events = sum(patch.advance(0.6, 0.7) for _ in range(round(35 / STEP)))
    assert rot_events == 1
    assert patch.stage == CarrotStage.ROTTEN
    assert not patch.harvest(8)

    for _ in range(round(15 / STEP)):
        patch.advance(0.6, 0.7)
    assert patch.stage == CarrotStage.GROWING


def test_one_ripe_carrot_feeds_only_one_rabbit() -> None:
    sim = LifeSimulation(line_habitat(), 3, populate=False)
    sim.plants[0, 0] = CarrotPatch(CarrotStage.ROTTEN)
    rabbits = [sim._add_animal(Species.RABBIT, sex, (0, 0), adult=True) for sex in Sex]
    for rabbit in rabbits:
        rabbit.hunger = 0.7

    sim.step()
    assert sim.stats.carrots_eaten == 0
    for rabbit in rabbits:
        rabbit.busy = 0
    sim.plants[0, 0] = CarrotPatch(CarrotStage.RIPE)
    sim.step()
    assert sim.stats.carrots_eaten == 1
    assert [rabbit.hunger < 0.3 for rabbit in rabbits] == [True, False]
    assert sim.plants[0, 0].stage == CarrotStage.SEED


def test_foxes_compete_for_prey_and_eating_can_slow_an_overweight_fox() -> None:
    sim = LifeSimulation(line_habitat(), 7, populate=False)
    sim.plants[0, 0] = CarrotPatch(CarrotStage.RIPE)
    prey = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    prey.hunger = 0.2
    foxes = [sim._add_animal(Species.FOX, sex, (0, 0), adult=True) for sex in Sex]
    for fox in foxes:
        fox.hunger, fox.thirst, fox.weight = 0.7, 0.1, 1.12
    starting_speed = foxes[0].travel_speed

    sim.step()
    assert prey.id not in sim.animals
    assert sim.stats.deaths[Species.RABBIT, Death.PREDATION] == 1
    assert sim.plants[0, 0].stage == CarrotStage.RIPE
    assert foxes[0].hunger < 0.2 and foxes[0].overweight
    assert foxes[0].travel_speed < starting_speed
    assert foxes[1].hunger > 0.7 and not foxes[1].overweight


def test_thirst_drives_foxes_to_freshwater_and_can_kill() -> None:
    sim = LifeSimulation(line_habitat(7, water=True), 3, populate=False)
    fox = sim._add_animal(Species.FOX, Sex.FEMALE, (0, 0), adult=True)
    fox.thirst, fox.hunger = 0.75, 0.3
    sim.step()
    assert fox.action == Action.DRINK
    assert fox.next_cell == (1, 0)
    advance(sim, 6)
    assert sim.stats.drinks == 1
    assert fox.thirst < 0.2

    dry_sim = LifeSimulation(line_habitat(), 3, populate=False)
    thirsty = dry_sim._add_animal(Species.FOX, Sex.MALE, (0, 0), adult=True)
    thirsty.thirst = 0.9999
    dry_sim.step()
    assert thirsty.id not in dry_sim.animals
    assert dry_sim.stats.deaths[Species.FOX, Death.THIRST] == 1


@pytest.mark.parametrize("species", list(Species))
def test_reproduction_requires_opposite_sex_adults_and_gestation(
    species: Species,
) -> None:
    sim = LifeSimulation(line_habitat(water=True), 21, populate=False)
    mother = sim._add_animal(species, Sex.FEMALE, (0, 0), adult=True)
    second_female = sim._add_animal(species, Sex.FEMALE, (0, 0), adult=True)
    male = sim._add_animal(species, Sex.MALE, (0, 0))
    for animal in sim.animals.values():
        animal.hunger, animal.thirst, animal.urge = 0.10, 0.1, 1.0
    sim.step()
    assert [animal.mate_traits for animal in sim.animals.values()] == [None, None, None]

    male.age = RULES[species].adult_age
    for animal in sim.animals.values():
        animal.busy = 0.0
    sim.step()
    assert mother.mate_traits == male.traits
    assert second_female.mate_traits is None
    assert male.cooldown > 0 and mother.cooldown > 0
    advance(sim, RULES[species].gestation - STEP)
    assert sim.stats.births[species] == 0
    sim.step()
    count = sim.stats.births[species]
    assert 1 <= count <= (3 if species == Species.RABBIT else 2)
    litter = [animal for animal in sim.animals.values() if animal.id > 3]
    assert len(litter) == count
    assert all(
        not animal.adult and animal.age == 0 and animal.species == species
        for animal in litter
    )


def test_lifespans_vary_and_deaths_have_distinct_causes() -> None:
    sim = LifeSimulation(line_habitat(), 23, populate=False)
    rabbit_a = sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    rabbit_b = sim._add_animal(Species.RABBIT, Sex.MALE, (0, 0), adult=True)
    assert rabbit_a.lifespan != rabbit_b.lifespan
    rabbit_a.age = rabbit_a.lifespan - STEP
    rabbit_b.age = rabbit_b.lifespan - 2 * STEP
    fox = sim._add_animal(Species.FOX, Sex.FEMALE, (0, 0), adult=True)
    fox.hunger = 0.9999
    sim.step()
    assert list(sim.animals) == [rabbit_b.id]
    assert sim.stats.deaths[Species.FOX, Death.HUNGER] == 1
    assert sim.stats.deaths[Species.RABBIT, Death.AGE] == 1
    sim.step()
    assert not sim.animals
    assert sim.stats.deaths[Species.RABBIT, Death.AGE] == 2


def test_seeded_generated_habitat_and_ecosystem_replay() -> None:
    seed = 2026
    terrain = Terrain(TerrainParams(seed=seed, grid=61))
    habitat = Habitat.from_terrain(terrain)
    first = LifeSimulation(habitat, seed)
    second = LifeSimulation(Habitat.from_terrain(terrain), seed)
    assert {animal.species for animal in first.animals.values()} == set(Species)
    assert all(habitat.land[cell].fertile for cell in first.plants)
    assert habitat.freshwater <= habitat.land.keys()
    for cell, soil in habitat.land.items():
        x, z = habitat.position(cell)
        assert terrain.sample_height(x, z) > terrain.sea_level_y
        for other in soil.neighbors:
            nx, nz = habitat.position(other)
            assert (
                terrain.sample_height((x + nx) * 0.5, (z + nz) * 0.5)
                > terrain.sea_level_y
            )

    advance(first, 250)
    advance(second, 250)
    assert first.animals == second.animals
    assert first.plants == second.plants
    assert first.stats == second.stats
    assert (
        first.stats.carrots_rotted and first.stats.carrots_eaten and first.stats.drinks
    )
    assert first.stats.deaths[Species.RABBIT, Death.PREDATION] > 0
    assert first.stats.births[Species.RABBIT] > 0
    living = Counter(animal.species for animal in first.animals.values())
    assert all(
        living[species] <= rules.maximum_population for species, rules in RULES.items()
    )


def test_generated_river_banks_supply_freshwater() -> None:
    terrain = Terrain(TerrainParams(seed=2026, grid=61, river_threshold=15))
    habitat = Habitat.from_terrain(terrain)
    assert terrain.river_edges
    assert habitat.freshwater
    assert not habitat.springs
    assert habitat.freshwater <= habitat.land.keys()
    assert all(habitat.land[cell].elevation > 0 for cell in habitat.freshwater)


def test_rabbits_route_to_burrows_and_keep_metabolizing_underground() -> None:
    sim = LifeSimulation(line_habitat(7), 3, populate=False)
    sim.burrows.add((3, 0))
    rabbit = sim._add_animal(Species.RABBIT, Sex.FEMALE, (1, 0), adult=True)
    fox = sim._add_animal(Species.FOX, Sex.MALE, (0, 0), adult=True)
    rabbit.hunger, fox.hunger, fox.busy = 0.15, 0.1, 10
    sim.step()
    assert rabbit.action == Action.SEEK_BURROW
    assert rabbit.next_cell == (2, 0)
    advance(sim, 2)
    assert rabbit.cell == (3, 0) and rabbit.sheltered
    assert sim.stats.burrow_visits == 1
    assert not rabbit.receptive

    # A fox reaching the entrance cannot hunt a rabbit underground.
    fox.cell, fox.hunger, fox.thirst, fox.busy = rabbit.cell, 0.85, 0, 0
    previous_hunger = rabbit.hunger
    sim.step()
    assert rabbit.id in sim.animals and rabbit.sheltered
    assert rabbit.hunger > previous_hunger
    assert sim.stats.deaths[Species.RABBIT, Death.PREDATION] == 0

    fox.busy = 10
    advance(sim, rabbit.shelter_time + STEP)
    assert not rabbit.sheltered and rabbit.shelter_cooldown > 0


def test_burrows_limit_entry_capacity() -> None:
    sim = LifeSimulation(line_habitat(), 3, populate=False)
    sim.burrows.add((0, 0))
    for _ in range(5):
        sim._add_animal(Species.RABBIT, Sex.FEMALE, (0, 0), adult=True)
    fox = sim._add_animal(Species.FOX, Sex.MALE, (0, 0), adult=True)
    fox.busy = 10
    sim.step()
    assert sum(animal.sheltered for animal in sim.animals.values()) == 3
    assert sim.stats.burrow_visits == 3


def test_fox_mother_seeks_a_den_and_pups_emerge_after_birth() -> None:
    sim = LifeSimulation(line_habitat(7, water=True), 21, populate=False)
    sim.dens.add((3, 0))
    mother = sim._add_animal(Species.FOX, Sex.FEMALE, (0, 0), adult=True)
    father = sim._add_animal(Species.FOX, Sex.MALE, (0, 0), adult=True)
    mother.hunger, mother.thirst = 0.1, 0.1
    sim._mate(mother, father)
    mother.gestation = 6.0
    advance(sim, 3)
    assert mother.cell == (3, 0) and mother.action == Action.NEST
    advance(sim, 3)
    assert sim.stats.den_litters == 1
    cubs = [animal for animal in sim.animals.values() if not animal.adult]
    assert len(cubs) == sim.stats.births[Species.FOX]
    assert all(animal.sheltered and animal.cell == (3, 0) for animal in cubs)
    advance(sim, 6)
    assert all(not animal.sheltered for animal in cubs)
