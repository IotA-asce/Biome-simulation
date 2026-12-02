"""Seeded plant and animal dynamics, independent of frame rate and rendering."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from math import hypot, sin, tau

from biome_sim.aquatic import AquaticLife
from biome_sim.berries import BerryField
from biome_sim.birds import CoastalBirds
from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell, Habitat
from biome_sim.nutrients import CarrionCycle, Remains
from biome_sim.observations import HISTORY_SECONDS, SAMPLE_SECONDS, Observation
from biome_sim.pollination import Bloom, Pollination
from biome_sim.rainwater import RainPools
from biome_sim.raptors import IslandHawks
from biome_sim.salmon import SalmonRun
from biome_sim.scenario import Scenario
from biome_sim.shore import ShoreDrift
from biome_sim.story import (
    EventKind,
    LandmarkMap,
    StoryEvent,
    StoryLog,
    character_name,
    clan_name,
)
from biome_sim.terrain.terrain import Terrain
from biome_sim.wetlands import WetlandFrogs
from biome_sim.weather import SEASON_LENGTH, Condition, Weather, daylight, season_at
from biome_sim.wildfire import WildfireField

STEP = 0.125  # Simulated seconds per tick.
BURROW_CAPACITY = 3
FOX_BREEDING_WEIGHT = 0.98
WOLF_BREEDING_WEIGHT = 1.02
NEWBORN_SHELTER_SECONDS = 5.0
THUMP_TICKS = round(1.875 / STEP)
THUMP_COOLDOWN_TICKS = round(7.0 / STEP)
THUMP_OFFSETS = tuple(
    (dx, dz, abs(dx) + abs(dz))
    for dx in range(-3, 4)
    for dz in range(-3, 4)
    if abs(dx) + abs(dz) <= 3
)


class CarrotStage(StrEnum):
    SEED = "seed"
    GROWING = "growing"
    RIPE = "ripe"
    ROTTEN = "rotten"


@dataclass(slots=True)
class CarrotPatch:
    stage: CarrotStage = CarrotStage.SEED
    progress: float = 0.0
    dormancy: float = 0.0

    def advance(self, moisture: float, warmth: float, fertility: float = 0.0) -> bool:
        """Advance the patch and report once when a ripe carrot rots."""
        if self.stage == CarrotStage.SEED:
            self.dormancy = max(0.0, self.dormancy - STEP)
            if not self.dormancy and 0.39 <= moisture <= 0.86 and warmth >= 0.28:
                self.stage = CarrotStage.GROWING
        elif self.stage == CarrotStage.GROWING:
            if 0.33 <= moisture <= 0.90 and warmth >= 0.18:
                self.progress += (
                    STEP
                    * (0.50 + warmth + min(moisture, 0.68))
                    * (1 + 0.55 * fertility)
                )
                if self.progress >= 25.0:
                    self.stage = CarrotStage.RIPE
                    self.progress = 0.0
        else:
            self.progress += STEP
            if self.stage == CarrotStage.RIPE and self.progress >= 34.0:
                self.stage = CarrotStage.ROTTEN
                self.progress = 0.0
                return True
            if self.stage == CarrotStage.ROTTEN and self.progress >= 9.0:
                self.stage = CarrotStage.SEED
                self.progress = 0.0
                self.dormancy = 5.0
        return False

    def harvest(self, dormancy: float) -> bool:
        if self.stage != CarrotStage.RIPE:
            return False
        self.stage = CarrotStage.SEED
        self.progress = 0.0
        self.dormancy = dormancy
        return True


class Species(StrEnum):
    RABBIT = "rabbit"
    FOX = "fox"
    WOLF = "wolf"


class Sex(StrEnum):
    MALE = "male"
    FEMALE = "female"


class Action(StrEnum):
    ROAM = "roaming"
    FORAGE = "seeking carrots"
    HUNT = "hunting rabbits"
    SCAVENGE = "seeking carrion"
    EAT_CARRION = "eating carrion"
    STALK = "stalking rabbit"
    FLEE = "fleeing fox"
    DRINK = "seeking water"
    MATE = "seeking mate"
    CALL = "waiting for mate"
    REST = "resting"
    EAT = "eating"
    WATER = "drinking"
    COURT = "mating"
    SEEK_BURROW = "fleeing to burrow"
    BURROW = "sheltering in burrow"
    DEN = "seeking den"
    NEST = "at den"
    SEEK_NURSERY = "seeking nursery"
    NURSERY = "nesting in burrow"


class Death(StrEnum):
    AGE = "old age"
    HUNGER = "starvation"
    THIRST = "dehydration"
    PREDATION = "predation"


@dataclass(frozen=True, slots=True)
class SpeciesRules:
    speed: float
    hunger_per_second: float
    thirst_per_second: float
    adult_age: float
    lifespan: tuple[float, float]
    gestation: float
    breeding_interval: float
    maximum_population: int


RULES = {
    Species.RABBIT: SpeciesRules(
        5.4, 0.0075, 0.0, 22.0, (155.0, 335.0), 12.0, 35.0, 360
    ),
    Species.FOX: SpeciesRules(
        6.8, 0.0056, 0.0060, 34.0, (220.0, 440.0), 20.0, 42.0, 36
    ),
    Species.WOLF: SpeciesRules(
        7.3, 0.0040, 0.0042, 30.0, (380.0, 680.0), 16.0, 36.0, 20
    ),
}


@dataclass(frozen=True, slots=True)
class Traits:
    boldness: float
    sociability: float
    speed: float
    stamina: float
    metabolism: float
    coat: float = 0.5
    size: float = 1.0
    vision: float = 1.0


@dataclass(slots=True)
class LifeBiography:
    origin_island: int = 0
    escapes: int = 0
    hunts: int = 0
    offspring: int = 0
    crossings: int = 0
    milestones: list[str] = field(default_factory=list)

    def score(self) -> int:
        return self.escapes + 3 * self.hunts + 2 * self.offspring + 5 * self.crossings

    def note(self, text: str) -> None:
        if len(self.milestones) < 6:
            self.milestones.append(text)


@dataclass(slots=True)
class Animal:
    id: int
    species: Species
    sex: Sex
    cell: Cell
    traits: Traits
    age: float
    lifespan: float
    hunger: float
    thirst: float
    weight: float
    stamina: float = 1.0
    urge: float = 0.0
    cooldown: float = 0.0
    action: Action = Action.ROAM
    previous_cell: Cell | None = None
    next_cell: Cell | None = None
    distance_traveled: float = 0.0
    progress: float = 0.0
    busy: float = 0.0
    gestation: float = 0.0
    mate_traits: Traits | None = None
    mate_generation: int = 1
    mate_id: int | None = None
    shelter_time: float = 0.0
    shelter_cooldown: float = 0.0
    mother_id: int | None = None
    last_thump: int = -THUMP_COOLDOWN_TICKS
    heard_thump: int = -THUMP_TICKS * 2
    gait_blend: float = 0.0
    generation: int = 1
    lineage_id: int = 0
    parent_ids: tuple[int, int] | None = None
    biography: LifeBiography = field(default_factory=LifeBiography)
    name: str = ""
    clan_name: str = ""
    _elder_noted: bool = False
    _last_fire_tick: int = -200
    bond_partner_id: int | None = None
    _last_clash_tick: int = -160

    @property
    def variant_name(self) -> str:
        c = self.traits.coat
        if self.species == Species.RABBIT:
            if c < 0.25:
                return "Dusky Slate"
            if c < 0.52:
                return "Meadow Brown"
            if c < 0.78:
                return "Sandy Dune"
            return "Pale Frost"
        if self.species == Species.WOLF:
            if c < 0.35:
                return "Black Timber"
            if c < 0.72:
                return "Grey Pack"
            return "Arctic White"
        if c < 0.22:
            return "Silver Fox"
        if c < 0.55:
            return "Amber Russet"
        if c < 0.82:
            return "Classic Red"
        return "Pale Cross"

    @property
    def coat_color(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        c = self.traits.coat
        if self.species == Species.RABBIT:
            if c < 0.25:
                body, back = (0.36, 0.31, 0.29), (0.24, 0.21, 0.19)
            elif c < 0.52:
                body, back = (0.68, 0.58, 0.46), (0.49, 0.41, 0.31)
            elif c < 0.78:
                body, back = (0.80, 0.70, 0.52), (0.64, 0.54, 0.38)
            else:
                body, back = (0.89, 0.90, 0.91), (0.74, 0.76, 0.80)
        elif self.species == Species.WOLF:
            if c < 0.35:
                body, back = (0.18, 0.18, 0.20), (0.11, 0.11, 0.13)
            elif c < 0.72:
                body, back = (0.48, 0.49, 0.51), (0.34, 0.35, 0.38)
            else:
                body, back = (0.84, 0.85, 0.87), (0.68, 0.70, 0.74)
        else:
            if c < 0.22:
                body, back = (0.25, 0.24, 0.27), (0.17, 0.16, 0.19)
            elif c < 0.55:
                body, back = (0.67, 0.29, 0.11), (0.54, 0.21, 0.08)
            elif c < 0.82:
                body, back = (0.75, 0.24, 0.075), (0.62, 0.18, 0.07)
            else:
                body, back = (0.84, 0.57, 0.33), (0.70, 0.45, 0.25)
        if self.age >= self.lifespan * 0.68:
            silver = min(0.42, (self.age / max(1.0, self.lifespan) - 0.68) * 1.3)
            sr, sg, sb = 0.86, 0.88, 0.91
            body = (
                body[0] + (sr - body[0]) * silver,
                body[1] + (sg - body[1]) * silver,
                body[2] + (sb - body[2]) * silver,
            )
            back = (
                back[0] + (sr - back[0]) * silver,
                back[1] + (sg - back[1]) * silver,
                back[2] + (sb - back[2]) * silver,
            )
        return body, back

    @property
    def sheltered(self) -> bool:
        return self.shelter_time > 0

    @property
    def adult(self) -> bool:
        return self.age >= RULES[self.species].adult_age

    @property
    def overweight(self) -> bool:
        return self.species in (Species.FOX, Species.WOLF) and self.weight >= 1.2

    @property
    def receptive(self) -> bool:
        # The distributions overlap. A sociable female can seek earlier than a reserved male.
        threshold = (
            0.76 if self.sex == Sex.FEMALE else 0.65
        ) - self.traits.sociability * 0.24
        min_weight = (
            FOX_BREEDING_WEIGHT
            if self.species == Species.FOX
            else WOLF_BREEDING_WEIGHT
            if self.species == Species.WOLF
            else 0.0
        )
        enough_reserves = (
            self.species == Species.RABBIT
            or self.sex != Sex.FEMALE
            or self.weight >= min_weight
        )
        return (
            self.adult
            and enough_reserves
            and not self.sheltered
            and self.cooldown <= 0
            and self.mate_traits is None
            and self.urge >= threshold
            and self.hunger < 0.65
            and self.thirst < 0.65
            and self.stamina > 0.34
        )

    def fox_gait_at(self, elapsed: float) -> float:
        target = float(self.action == Action.HUNT) - float(self.action == Action.STALK)
        rate = max(0.0, elapsed) * 3
        return self.gait_blend + max(-rate, min(rate, target - self.gait_blend))

    @property
    def travel_speed(self) -> float:
        weight_penalty = (
            1.0 + 1.65 * max(0.0, self.weight - 1.08)
            if self.species in (Species.FOX, Species.WOLF)
            else 1.0
        )
        pace = 0.78
        if self.action == Action.STALK:
            pace = 0.62
        elif self.action in (Action.FLEE, Action.HUNT, Action.SEEK_BURROW):
            pace = 1.0
        growth = 1.0 if self.adult else 0.70
        nimble = 1.04 - 0.14 * (self.traits.size - 1.0)
        return (
            RULES[self.species].speed
            * self.traits.speed
            * (0.63 + 0.37 * self.stamina)
            * pace
            * growth
            * nimble
            / weight_penalty
        )


@dataclass(frozen=True, slots=True)
class Thump:
    threat: Cell
    tick: int


@dataclass(slots=True)
class LifeStats:
    births: Counter[Species] = field(default_factory=Counter)
    deaths: Counter[tuple[Species, Death]] = field(default_factory=Counter)
    carrots_eaten: int = 0
    carrots_rotted: int = 0
    drinks: int = 0
    burrow_visits: int = 0
    den_litters: int = 0
    burrow_litters: int = 0
    thumps: int = 0
    warnings_heard: int = 0
    island_crossings: int = 0


class LifeSimulation:
    def __init__(
        self,
        habitat: Habitat,
        seed: int,
        *,
        populate: bool = True,
        terrain: Terrain | None = None,
        scenario: Scenario = Scenario.NATURAL,
    ):
        self.habitat = habitat
        self.seed = seed
        self.scenario = scenario
        self.landmarks = LandmarkMap.from_world(terrain, habitat, seed)
        self.story = StoryLog()
        self.rng = Mulberry32(seed ^ 0x4C494645)
        self.weather = Weather(seed)
        self.ticks = 0
        self.animals: dict[int, Animal] = {}
        self.plants: dict[Cell, CarrotPatch] = {}
        self.carrion = CarrionCycle(habitat)
        self.shore = ShoreDrift(terrain if populate else None, habitat, seed)
        self.pools = RainPools(habitat, terrain if populate else None)
        self.wetlands = WetlandFrogs(habitat, self.pools, seed)
        self.aquatic = (
            AquaticLife(terrain, seed) if terrain is not None and populate else None
        )
        self.coastal = (
            CoastalBirds(terrain, self.aquatic, seed)
            if terrain is not None and self.aquatic is not None
            else None
        )
        self.stats = LifeStats()
        self.clan_births: Counter[int] = Counter()
        self.clan_species: dict[int, Species] = {}
        self.clan_islands: dict[int, set[int]] = {}
        self.notable_history: list[dict[str, object]] = []
        self.thumps: dict[Cell, Thump] = {}
        self.history: deque[Observation] = deque(
            maxlen=HISTORY_SECONDS // SAMPLE_SECONDS + 1
        )
        self.focus: Cell | None = None
        self.burrows: set[Cell] = set()
        self.dens: set[Cell] = set()
        self._burrow_cache: tuple[int, dict[int, list[Cell]]] = (-1, {})
        self._next_id = 1
        if populate:
            self._populate()
            self._place_shelters(seed)
        occupied = (
            frozenset(self.plants)
            | self.burrows
            | self.dens
            | habitat.freshwater
            | self.pools.basins.keys()
        )
        self.pollination = Pollination(habitat, seed, occupied, populate=populate)
        berry_occupied = occupied | frozenset(self.pollination.flowers) | frozenset(self.pollination.hives)
        self.berries = BerryField(habitat, seed, berry_occupied, populate=populate)
        self.wildfire = WildfireField(
            habitat, seed, ignite_early=(scenario == Scenario.WILDFIRE)
        )
        self.salmon = SalmonRun(terrain if populate else None, habitat, seed)
        self.hawks = (
            IslandHawks(terrain, habitat, seed, populate=populate and scenario != Scenario.NO_HAWKS)
            if populate
            else None
        )
        if scenario == Scenario.NO_FOXES:
            self.animals = {
                key: animal
                for key, animal in self.animals.items()
                if animal.species != Species.FOX
            }
        elif scenario == Scenario.DROUGHT:
            self.weather.condition = Condition.DRY
            self.weather.remaining = 105.0
            self.weather.dry = 0.82
            self.weather.moisture_delta = -0.13
            self.pools.drain_for_drought()
        elif scenario == Scenario.NO_BEES:
            self.pollination.workers.clear()
            for hive in self.pollination.hives.values():
                hive.stores = 0.0
        elif scenario == Scenario.NO_BIRDS and self.coastal is not None:
            for colony in self.coastal.colonies:
                colony.birds.clear()
        elif scenario == Scenario.NO_WOLVES:
            self.animals = {
                key: animal
                for key, animal in self.animals.items()
                if animal.species != Species.WOLF
            }
        elif scenario == Scenario.PERMANENT_WATER:
            self.pools.disable()
        elif scenario == Scenario.WILDFIRE:
            self.weather.condition = Condition.DRY
            self.weather.remaining = 60.0
            self.weather.dry = 0.80
            self.weather.moisture_delta = -0.10
        self._water_routes = self._freshwater_routes()
        founders = Counter(animal.species for animal in self.animals.values())
        self._record_observation(founders)

    @property
    def time(self) -> float:
        return self.ticks * STEP

    def _record_story(
        self,
        kind: EventKind,
        animal: Animal,
        summary: str,
        *,
        drama: int = 2,
        partner_id: int | None = None,
        cell: Cell | None = None,
    ) -> None:
        loc_cell = animal.cell if cell is None else cell
        x, z = self.habitat.position(loc_cell) if loc_cell in self.habitat.land else (0.0, 0.0)
        location = self.landmarks.describe(x, z, self.habitat.island_of(loc_cell))
        self.story.record(
            StoryEvent(
                tick=self.ticks,
                time=self.time,
                season=season_at(self.time),
                kind=kind,
                drama=drama,
                actor_id=animal.id,
                actor_name=animal.name or f"#{animal.id}",
                clan_name=animal.clan_name,
                species=animal.species.value,
                location=location,
                summary=summary,
                partner_id=partner_id,
                cell=loc_cell,
            )
        )

    def _range(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _choice[T](self, choices: list[T] | tuple[T, ...]) -> T:
        return choices[int(self.rng.random() * len(choices))]

    def _freshwater_routes(self) -> dict[Cell, Cell]:
        # Multi-source search: each reachable cell points one safe step toward fresh water.
        queue = deque(sorted(self.habitat.freshwater | self.pools.active))
        routes = {cell: cell for cell in queue}
        while queue:
            cell = queue.popleft()
            for neighbor in self.habitat.land[cell].neighbors:
                if neighbor not in routes:
                    routes[neighbor] = cell
                    queue.append(neighbor)
        return routes

    def _populate(self) -> None:
        for cell, ground in self.habitat.land.items():
            if not ground.fertile or self.rng.random() >= 0.36:
                continue
            roll = self.rng.random()
            if roll < 0.39 and ground.moisture >= 0.39:
                patch = CarrotPatch(CarrotStage.RIPE, self._range(0.0, 20.0))
            elif roll < 0.76 and ground.moisture >= 0.39:
                patch = CarrotPatch(CarrotStage.GROWING, self._range(0.0, 24.0))
            else:
                patch = CarrotPatch(dormancy=self._range(0.0, 12.0))
            if cell not in self.pools.basins:
                self.plants[cell] = patch
        if not self.plants:
            return
        forage = [cell for cell in self.plants if self.habitat.island_of(cell) == 0] or list(self.plants)
        center_x = sum(cell[0] for cell in forage) / len(forage)
        center_z = sum(cell[1] for cell in forage) / len(forage)
        self.focus = min(
            forage,
            key=lambda cell: (cell[0] - center_x) ** 2 + (cell[1] - center_z) ** 2,
        )
        founders = min(96, max(2, len(forage) // 13))
        # Center a vibrant opening cluster near the camera and spread the rest across plains & plateaus.
        near_center = sorted(
            forage,
            key=lambda cell: (cell[0] - center_x) ** 2 + (cell[1] - center_z) ** 2,
        )
        nearby = near_center[: max(12, len(near_center) // 4)]
        all_forage = sorted(self.plants)
        for i in range(founders):
            pool = nearby if i % 3 == 0 else (all_forage if i % 3 == 1 else forage)
            self._add_animal(
                Species.RABBIT,
                list(Sex)[i % 2],
                self._choice(pool),
                adult=True,
            )
        river = sorted(self.habitat.freshwater)
        if not river or founders < 4:
            return
        hunting_ground = [
            cell
            for cell in all_forage
            if any(abs(cell[0] - col) + abs(cell[1] - row) <= 15 for col, row in river)
        ] or all_forage
        fox_pairs = min(7, max(1, founders // 13))
        fox_territories: list[Cell] = []
        for i in range(fox_pairs):
            pool = nearby if i == 0 else hunting_ground
            territory = self._choice(pool)
            for _ in range(16):
                cand = self._choice(pool)
                if all(hypot(cand[0] - c, cand[1] - r) >= 12 for c, r in fox_territories):
                    territory = cand
                    break
            fox_territories.append(territory)
            self._add_animal(Species.FOX, Sex.MALE, territory, adult=True)
            adjacent = self.habitat.land[territory].neighbors
            self._add_animal(
                Species.FOX,
                Sex.FEMALE,
                self._choice(adjacent) if adjacent else territory,
                adult=True,
            )
        if founders >= 8:
            wolf_pairs = min(4, max(1, founders // 22))
            wolf_territories: list[Cell] = []
            for _ in range(wolf_pairs):
                wolf_territory = self._choice(hunting_ground)
                for _ in range(20):
                    cand = self._choice(hunting_ground)
                    if all(hypot(cand[0] - c, cand[1] - r) >= 18 for c, r in wolf_territories):
                        wolf_territory = cand
                        break
                wolf_territories.append(wolf_territory)
                male = self._add_animal(Species.WOLF, Sex.MALE, wolf_territory, adult=True)
                adjacent = self.habitat.land[wolf_territory].neighbors
                self._add_animal(
                    Species.WOLF,
                    Sex.FEMALE,
                    self._choice(adjacent) if adjacent else wolf_territory,
                    adult=True,
                    lineage_id=male.lineage_id,
                )

    def _place_shelters(self, seed: int) -> None:
        if not self.plants:
            return
        rng = Mulberry32(seed ^ 0x5348454C)
        soils = self.habitat.land
        candidates = [
            cell
            for cell, ground in soils.items()
            if cell not in self.plants
            and cell not in self.habitat.freshwater
            and cell not in self.pools.basins
            and len(ground.neighbors) >= 2
            and 2.0 <= ground.elevation <= 22.0
            and ground.slope <= 0.44
            and ground.moisture <= 0.72
        ]
        candidates.sort(key=lambda cell: rng.random())
        for cell in candidates:
            if all(
                hypot(cell[0] - col, cell[1] - row) >= 6 for col, row in self.burrows
            ):
                self.burrows.add(cell)
                if len(self.burrows) >= min(72, max(1, len(soils) // 75)):
                    break
        for cell in candidates:
            if (
                cell in self.burrows
                or soils[cell].elevation < 3
                or soils[cell].moisture > 0.61
            ):
                continue
            if all(hypot(cell[0] - col, cell[1] - row) >= 13 for col, row in self.dens):
                self.dens.add(cell)
                if len(self.dens) >= min(18, max(1, len(soils) // 280)):
                    break

    def _add_animal(
        self,
        species: Species,
        sex: Sex,
        cell: Cell,
        *,
        adult: bool = False,
        parents: tuple[Traits, Traits] | None = None,
        generation: int = 1,
        lineage_id: int | None = None,
        parent_ids: tuple[int, int] | None = None,
    ) -> Animal:
        def inherit(name: str, low: float, high: float) -> float:
            if parents is None:
                return self._range(low, high)
            parental_mean = (
                getattr(parents[0], name) + getattr(parents[1], name)
            ) * 0.5
            span = high - low
            # Small heritable drift plus occasional larger variant mutation
            if self.rng.random() < 0.06:
                delta = self._range(-0.18, 0.18) * span
            else:
                delta = self._range(-0.07, 0.07) * span
            return max(low, min(high, parental_mean + delta))

        male = sex == Sex.MALE
        traits = Traits(
            boldness=inherit(
                "boldness", 0.22 if male else 0.08, 0.98 if male else 0.86
            ),
            sociability=inherit(
                "sociability", 0.12 if male else 0.24, 0.88 if male else 0.98
            ),
            speed=inherit("speed", 0.84, 1.22),
            stamina=inherit("stamina", 0.72, 1.28),
            metabolism=inherit("metabolism", 0.83, 1.17),
            coat=inherit("coat", 0.02, 0.98),
            size=inherit("size", 0.82, 1.22),
            vision=inherit("vision", 0.80, 1.25),
        )
        rules = RULES[species]
        cid = self._next_id if lineage_id is None or lineage_id <= 0 else lineage_id
        isl = self.habitat.island_of(cell)
        animal = Animal(
            id=self._next_id,
            species=species,
            sex=sex,
            cell=cell,
            traits=traits,
            age=self._range(rules.adult_age, rules.adult_age + 25) if adult else 0.0,
            lifespan=self._range(*rules.lifespan),
            hunger=self._range(0.22, 0.51) if adult else 0.16,
            thirst=self._range(0.14, 0.40) if adult and species != Species.RABBIT else 0.0,
            weight=self._range(0.95, 1.16) if adult and species != Species.RABBIT else 1.0,
            urge=self._range(0.28, 0.69) if adult else 0.0,
            generation=generation,
            lineage_id=cid,
            parent_ids=parent_ids,
            biography=LifeBiography(origin_island=isl),
            name=character_name(self.seed, self._next_id, species.value),
            clan_name=clan_name(self.seed, cid, species.value),
        )
        self.clan_species.setdefault(cid, species)
        self.clan_islands.setdefault(cid, set()).add(isl)
        self._next_id += 1
        self.animals[animal.id] = animal
        return animal

    def step(self) -> None:
        self.ticks += 1
        phase = tau * self.time / SEASON_LENGTH
        warmth = 0.57 + 0.32 * sin(phase)
        self.weather.step(STEP, warmth)
        warmth += self.weather.warmth_delta
        moisture_offset = 0.10 * sin(phase + 1.7) + self.weather.moisture_delta
        if self.pools.step(STEP, self.weather.rain, self.weather.dry, warmth):
            self._water_routes = self._freshwater_routes()
        local_water = self.pools.fed_soil
        self.carrion.step(STEP, warmth, self.weather.rain, self.plants)
        for ashed in self.wildfire.step(STEP, self.weather, warmth):
            if self.berries.bushes:
                self.berries.boost_near(ashed)
        for cell, plant in self.plants.items():
            if plant.advance(
                self.habitat.land[cell].moisture
                + moisture_offset
                + local_water.get(cell, 0.0),
                warmth,
                self.carrion.fertility.get(cell, 0.0)
                + self.wildfire.fertility_bonus(cell),
            ):
                self.stats.carrots_rotted += 1

        light = daylight(self.time)
        self.wetlands.step(STEP, warmth, self.weather.rain, light)
        prev_transfers = self.pollination.transfers
        self.pollination.step(STEP, warmth, moisture_offset, self.weather.rain, light)
        if self.pollination.transfers > prev_transfers and self.berries.bushes:
            for bee in self.pollination.workers.values():
                if bee.pollen_from is not None:
                    self.berries.boost_near(bee.cell)
        self.berries.step(STEP, warmth, moisture_offset, self.weather.rain)
        if self.hawks is not None:
            rabbits_now = [a for a in self.animals.values() if a.species == Species.RABBIT]
            for prey in self.hawks.step(
                STEP, self.time, light, self.weather.rain, rabbits_now, self.wetlands, self._seasonal_frost()
            ):
                if prey.id in self.animals:
                    self._kill(prey, Death.PREDATION)
        if self.aquatic is not None:
            threats = (
                self.coastal.diving_positions() if self.coastal is not None else ()
            )
            self.aquatic.step(STEP, self.time, light, warmth, threats=threats)
            self.shore.step(
                self.time, self.weather.rain, self.aquatic.losses, self.carrion
            )
        if self.coastal is not None:
            self.coastal.step(STEP, self.time, light, self.weather.rain)
        self.salmon.step(STEP, self.time)
        population: Counter[Species] = Counter()
        occupants: dict[Cell, list[Animal]] = defaultdict(list)
        due: list[Animal] = []
        predators: list[Animal] = []
        wolves: list[Animal] = []
        predator_grid: dict[tuple[int, int], list[Animal]] = defaultdict(list)
        wolf_grid: dict[tuple[int, int], list[Animal]] = defaultdict(list)
        species_grid: dict[tuple[Species, int, int], list[Animal]] = defaultdict(list)
        wolves_by_lineage: dict[int, list[Animal]] = defaultdict(list)
        for animal in tuple(self.animals.values()):
            death = self._advance_animal(animal)
            if death is not None:
                self._kill(animal, death)
                continue
            population[animal.species] += 1
            c_col, c_row = animal.cell
            species_grid[(animal.species, c_col // 8, c_row // 8)].append(animal)
            if animal.species in (Species.FOX, Species.WOLF):
                predators.append(animal)
                predator_grid[(c_col // 4, c_row // 4)].append(animal)
                if animal.species == Species.WOLF:
                    wolves.append(animal)
                    wolf_grid[(c_col // 4, c_row // 4)].append(animal)
                    wolves_by_lineage[animal.lineage_id].append(animal)
            occupants[animal.cell].append(animal)
            if animal.mate_traits is not None and animal.gestation <= 0:
                due.append(animal)

        if self.ticks % 4 == 0:
            self._update_thumps(occupants, predators)

        for animal in tuple(self.animals.values()):
            if (
                animal.id in self.animals
                and animal.next_cell is None
                and animal.busy <= 0
            ):
                prey = self._decide(
                    animal,
                    occupants,
                    population,
                    predators,
                    wolves,
                    predator_grid=predator_grid,
                    wolf_grid=wolf_grid,
                    species_grid=species_grid,
                    wolves_by_lineage=wolves_by_lineage,
                )
                if prey is not None:
                    occupants[prey.cell].remove(prey)
                    population[prey.species] -= 1
                    self._kill(prey, Death.PREDATION)
                    if animal.species == Species.WOLF:
                        self.carrion.leave_remains(prey.cell)
                    animal.biography.hunts += 1
                    if animal.biography.hunts in (1, 3, 6):
                        animal.biography.note(f"Hunt #{animal.biography.hunts} ({prey.species}) at {int(self.time)}s")
                    if animal.biography.hunts == 1:
                        self._record_story(
                            EventKind.FIRST_HUNT,
                            animal,
                            f"{animal.name} the {animal.species.value} made a first kill ({prey.name} the {prey.species.value})",
                            drama=3,
                            partner_id=prey.id,
                        )
                    elif prey.species == Species.FOX or animal.biography.hunts in (3, 6, 10):
                        self._record_story(
                            EventKind.APEX_HUNT,
                            animal,
                            f"{animal.name} of {animal.clan_name} brought down {prey.name} the {prey.species.value} (hunt #{animal.biography.hunts})",
                            drama=4,
                            partner_id=prey.id,
                        )
                    if animal.species == Species.WOLF:
                        ax, az = animal.cell
                        packmates = sorted(
                            (
                                (hypot(w.cell[0] - ax, w.cell[1] - az), w.id, w)
                                for w in wolves_by_lineage.get(animal.lineage_id, ())
                                if w.id != animal.id
                                and w.id in self.animals
                                and not w.sheltered
                                and hypot(w.cell[0] - ax, w.cell[1] - az) <= 5.0
                            ),
                            key=lambda item: (item[0], item[1]),
                        )
                        if packmates:
                            sharers = [item[2] for item in packmates[:2]]
                            for sharer in sharers:
                                sharer.hunger = max(0.0, sharer.hunger - 0.24)
                                sharer.weight = min(1.70, sharer.weight + 0.06)
                                sharer.biography.hunts += 1
                            self._record_story(
                                EventKind.PACK_HUNT,
                                animal,
                                f"{animal.name} and {sharers[0].name} of {animal.clan_name} shared a pack kill ({prey.name} the {prey.species.value})",
                                drama=4,
                                partner_id=sharers[0].id,
                            )

        for mother in due:
            if mother.id in self.animals:
                population[mother.species] += self._birth(
                    mother, population[mother.species]
                )

        if self.ticks % round(SAMPLE_SECONDS / STEP) == 0:
            self._record_observation(population)

    def _seasonal_frost(self) -> float:
        phase = tau * self.time / SEASON_LENGTH
        return max(0.0, -sin(phase) - 0.58) / 0.42

    @staticmethod
    def _stealth_offset(animal: Animal, frost: float) -> int:
        c = animal.traits.coat
        if frost >= 0.35 and c >= 0.72:
            return -1
        if frost < 0.20 and 0.24 <= c <= 0.72:
            return -1
        return 0

    def _record_observation(self, population: Counter[Species]) -> None:
        rabbits = [a for a in self.animals.values() if a.species == Species.RABBIT]
        mean_speed = sum(r.traits.speed for r in rabbits) / len(rabbits) if rabbits else 1.0
        mean_size = sum(r.traits.size for r in rabbits) / len(rabbits) if rabbits else 1.0
        mean_coat = sum(r.traits.coat for r in rabbits) / len(rabbits) if rabbits else 0.5
        max_gen = max((a.generation for a in self.animals.values()), default=1)
        self.history.append(
            Observation(
                second=int(self.time),
                rabbits=population[Species.RABBIT],
                foxes=population[Species.FOX],
                ripe_carrots=sum(
                    plant.stage == CarrotStage.RIPE for plant in self.plants.values()
                ),
                rain=self.weather.rain,
                open_flowers=sum(
                    flower.stage == Bloom.OPEN
                    for flower in self.pollination.flowers.values()
                ),
                bees_outside=sum(
                    bee.cell != bee.home or bee.destination is not None
                    for bee in self.pollination.workers.values()
                ),
                fish=sum(len(school.fish) for school in self.aquatic.schools)
                if self.aquatic is not None
                else 0,
                bees_total=len(self.pollination.workers),
                frogs=self.wetlands.living,
                tadpoles=self.wetlands.tadpoles,
                wet_pools=len(self.pools.active),
                birds=sum(len(colony.birds) for colony in self.coastal.colonies)
                if self.coastal is not None
                else 0,
                occupied_nests=sum(
                    bool(colony.birds) for colony in self.coastal.colonies
                )
                if self.coastal is not None
                else 0,
                rabbit_speed=round(mean_speed, 3),
                rabbit_size=round(mean_size, 3),
                rabbit_coat=round(mean_coat, 3),
                max_generation=max_gen,
                ripe_berries=self.berries.total_ripe,
                hawks=len(self.hawks.hawks) if self.hawks is not None else 0,
                wolves=population[Species.WOLF],
            )
        )

    def _kill(self, animal: Animal, cause: Death) -> None:
        del self.animals[animal.id]
        self.stats.deaths[animal.species, cause] += 1
        score = animal.biography.score()
        if score >= 4:
            entry = {
                "id": animal.id,
                "name": animal.name,
                "clan_name": animal.clan_name,
                "species": animal.species.value,
                "variant": animal.variant_name,
                "generation": animal.generation,
                "age": round(animal.age, 1),
                "cause_of_death": cause.value,
                "score": score,
                "origin_island": animal.biography.origin_island,
                "crossings": animal.biography.crossings,
                "escapes": animal.biography.escapes,
                "hunts": animal.biography.hunts,
                "offspring": animal.biography.offspring,
                "milestones": list(animal.biography.milestones),
            }
            self.notable_history.append(entry)
            self.notable_history.sort(key=lambda item: (-int(item["score"]), int(item["id"])))
            if len(self.notable_history) > 12:
                self.notable_history.pop()
        if score >= 3 or animal.generation >= 3 or animal._elder_noted:
            self._record_story(
                EventKind.PASSING,
                animal,
                f"{animal.name} of {animal.clan_name} passed from {cause.value} at age {animal.age:.0f}s with {animal.biography.offspring} offspring",
                drama=5 if score >= 8 else 4,
            )
        if (
            animal.species == Species.RABBIT
            and cause != Death.PREDATION
            and not animal.sheltered
        ):
            self.carrion.leave_remains(animal.cell)

    def _advance_animal(self, animal: Animal) -> Death | None:
        rules = RULES[animal.species]
        moving = animal.next_cell is not None
        sprint = moving and animal.action in (
            Action.HUNT,
            Action.FLEE,
            Action.SEEK_BURROW,
        )
        exertion = 1.09 if sprint else 1.0
        frost = self._seasonal_frost()
        cold_stress = frost * max(0.05, 1.0 - (animal.traits.size - 0.80) * 1.15)
        size_cost = 0.90 + 0.14 * animal.traits.size
        vision_cost = 1.0 + 0.05 * max(0.0, animal.traits.vision - 1.0)
        animal.age += STEP
        if not animal._elder_noted and animal.age >= animal.lifespan * 0.72:
            animal._elder_noted = True
            if animal.biography.score() >= 2:
                self._record_story(
                    EventKind.ELDER_MILESTONE,
                    animal,
                    f"{animal.name} reached elderhood in {animal.clan_name} (gen {animal.generation})",
                    drama=3,
                )
        animal.hunger += (
            STEP
            * rules.hunger_per_second
            * animal.traits.metabolism
            * exertion
            * size_cost
            * vision_cost
            * (1.0 + 0.10 * cold_stress)
        )
        animal.thirst += (
            STEP * rules.thirst_per_second * exertion * self.weather.thirst_multiplier
        )
        if animal.age >= animal.lifespan:
            return Death.AGE
        if animal.hunger >= 1.0:
            return Death.HUNGER
        if animal.thirst >= 1.0:
            return Death.THIRST
        if animal.species in (Species.FOX, Species.WOLF):
            animal.gait_blend = animal.fox_gait_at(STEP)
            rate = 0.00055 if animal.species == Species.WOLF else 0.00115
            loss = (rate + 0.0008 * animal.hunger + 0.00018 * moving) * animal.traits.metabolism
            animal.weight = max(0.72, animal.weight - STEP * loss)
        if animal.adult and animal.hunger < 0.69 and animal.thirst < 0.68:
            animal.urge = min(
                1.0, animal.urge + STEP * (0.010 + 0.006 * animal.traits.sociability)
            )
        animal.cooldown = max(0.0, animal.cooldown - STEP)
        animal.shelter_cooldown = max(0.0, animal.shelter_cooldown - STEP)
        if animal.sheltered:
            animal.shelter_time = max(0.0, animal.shelter_time - STEP)
            if not animal.sheltered or max(animal.hunger, animal.thirst) >= 0.82:
                animal.shelter_time = 0.0
                animal.shelter_cooldown = 7.0
        animal.busy = max(0.0, animal.busy - STEP)
        if animal.mate_traits is not None:
            animal.gestation -= STEP

        if animal.next_cell is not None:
            drain = 0.076 if sprint else 0.016
            animal.stamina = max(
                0.0, animal.stamina - STEP * drain / animal.traits.stamina
            )
            span_cells = max(
                1.0,
                hypot(
                    animal.next_cell[0] - animal.cell[0],
                    animal.next_cell[1] - animal.cell[1],
                ),
            )
            step_span = self.habitat.step * span_cells
            step_distance = STEP * animal.travel_speed
            animal.distance_traveled += min(
                step_distance, (1.0 - animal.progress) * step_span
            )
            animal.progress += step_distance / step_span
            if animal.progress >= 1.0:
                old_island = self.habitat.island_of(animal.cell)
                new_island = self.habitat.island_of(animal.next_cell)
                animal.previous_cell = animal.cell
                animal.cell = animal.next_cell
                animal.next_cell = None
                animal.progress = 0.0
                if new_island != old_island:
                    self.stats.island_crossings += 1
                    animal.biography.crossings += 1
                    self.clan_islands.setdefault(animal.lineage_id, set()).add(new_island)
                    animal.biography.note(f"Crossed to Island {new_island + 1} at {int(self.time)}s")
                    via = "winter ice bridge" if self._seasonal_frost() >= 0.42 else "shallow strait"
                    self._record_story(
                        EventKind.STRAIT_CROSSING,
                        animal,
                        f"{animal.name} of {animal.clan_name} crossed a {via} to Outer Isle {new_island + 1}",
                        drama=5,
                    )
        else:
            animal.stamina = min(
                1.0, animal.stamina + STEP * 0.15 * animal.traits.stamina
            )
        return None

    def _route(
        self,
        start: Cell,
        radius: int,
        matches: Callable[[Cell], bool],
        first_steps: set[Cell] | None = None,
    ) -> Cell | None:
        if matches(start):
            return start
        if radius <= 0:
            return None
        seen = {start}
        queue = deque([(start, start, 0)])
        while queue:
            cell, first, distance = queue.popleft()
            for neighbor in self.habitat.land[cell].neighbors:
                if neighbor in seen or (
                    distance == 0
                    and first_steps is not None
                    and neighbor not in first_steps
                ):
                    continue
                direction = neighbor if distance == 0 else first
                if matches(neighbor):
                    return direction
                seen.add(neighbor)
                if distance + 1 < radius:
                    queue.append((neighbor, direction, distance + 1))
        return None

    def _burrows_for_island(self, island: int | None) -> list[Cell]:
        if self._burrow_cache[0] != len(self.burrows):
            grouped: dict[int, list[Cell]] = defaultdict(list)
            for b in self.burrows:
                grouped[self.habitat.island_ids.get(b, 0)].append(b)
            self._burrow_cache = (len(self.burrows), dict(grouped))
        return self._burrow_cache[1].get(0 if island is None else island, [])

    def _decide(
        self,
        animal: Animal,
        occupants: dict[Cell, list[Animal]],
        population: Counter[Species],
        foxes: list[Animal],
        wolves: list[Animal] = (),
        *,
        predator_grid: dict[tuple[int, int], list[Animal]] | None = None,
        wolf_grid: dict[tuple[int, int], list[Animal]] | None = None,
        species_grid: dict[tuple[Species, int, int], list[Animal]] | None = None,
        wolves_by_lineage: dict[int, list[Animal]] | None = None,
    ) -> Animal | None:
        cell = animal.cell
        neighbors = self.habitat.land[cell].neighbors
        rabbit = animal.species == Species.RABBIT
        wolf = animal.species == Species.WOLF
        if animal.sheltered:
            return None
        if self.wildfire.burning and neighbors:
            fire = next(
                (
                    f
                    for f in self.wildfire.burning
                    if abs(f[0] - cell[0]) + abs(f[1] - cell[1]) <= 3
                ),
                None,
            )
            if fire is not None:
                safest = max(
                    neighbors,
                    key=lambda t: hypot(t[0] - fire[0], t[1] - fire[1]),
                )
                if self.ticks - animal._last_fire_tick >= 160:
                    animal._last_fire_tick = self.ticks
                    self._record_story(
                        EventKind.WILDFIRE_FLIGHT,
                        animal,
                        f"{animal.name} fled ahead of a wildfire flame front",
                        drama=4,
                    )
                self._move(animal, safest, Action.FLEE)
                return None
        if rabbit and self._avoid_foxes(
            animal, occupants, foxes, predator_grid=predator_grid
        ):
            return None
        if (
            animal.species == Species.FOX
            and wolves
            and max(animal.hunger, animal.thirst) < 0.65
            and animal.mate_traits is None
            and neighbors
        ):
            if wolf_grid is not None:
                wbx, wbz = cell[0] // 4, cell[1] // 4
                wolf_cands = [
                    w
                    for gx in (wbx - 1, wbx, wbx + 1)
                    for gz in (wbz - 1, wbz, wbz + 1)
                    for w in wolf_grid.get((gx, gz), ())
                ]
            else:
                wolf_cands = wolves
            scarce_courting = population[Species.FOX] <= 10 and animal.urge >= 0.72
            nearby_wolf = next(
                (
                    w
                    for w in wolf_cands
                    if not w.sheltered
                    and (not scarce_courting or w.action == Action.HUNT)
                    and abs(w.cell[0] - cell[0]) + abs(w.cell[1] - cell[1]) <= 3
                ),
                None,
            )
            if nearby_wolf is not None:
                safest = max(
                    neighbors,
                    key=lambda t: hypot(t[0] - nearby_wolf.cell[0], t[1] - nearby_wolf.cell[1]),
                )
                self._move(animal, safest, Action.FLEE)
                return None

        if (
            wolf
            and animal.adult
            and animal.hunger < 0.72
            and wolves
            and neighbors
            and self.ticks - animal._last_clash_tick >= 160
        ):
            if wolf_grid is not None:
                wbx, wbz = cell[0] // 4, cell[1] // 4
                clash_cands = [
                    w
                    for gx in (wbx - 1, wbx, wbx + 1)
                    for gz in (wbz - 1, wbz, wbz + 1)
                    for w in wolf_grid.get((gx, gz), ())
                ]
            else:
                clash_cands = wolves
            rival = next(
                (
                    w
                    for w in clash_cands
                    if w.id != animal.id
                    and w.adult
                    and not w.sheltered
                    and w.lineage_id != animal.lineage_id
                    and abs(w.cell[0] - cell[0]) + abs(w.cell[1] - cell[1]) <= 3
                    and self.ticks - w._last_clash_tick >= 160
                ),
                None,
            )
            if rival is not None:
                a_dom = (
                    animal.traits.size
                    * (0.65 + 0.35 * animal.traits.boldness)
                    * (0.70 + 0.30 * animal.stamina)
                )
                r_dom = (
                    rival.traits.size
                    * (0.65 + 0.35 * rival.traits.boldness)
                    * (0.70 + 0.30 * rival.stamina)
                )
                victor, loser = (
                    (animal, rival)
                    if (a_dom, animal.id) >= (r_dom, rival.id)
                    else (rival, animal)
                )
                animal._last_clash_tick = self.ticks
                rival._last_clash_tick = self.ticks
                loser.stamina = max(0.15, loser.stamina - 0.14)
                self._record_story(
                    EventKind.TERRITORY_CLASH,
                    victor,
                    f"{victor.name} ({victor.clan_name}) drove rival {loser.name} ({loser.clan_name}) off territory",
                    drama=4,
                    partner_id=loser.id,
                )
                victor.busy = max(victor.busy, 0.6)
                victor.action = Action.CALL
                if loser is animal:
                    safest = max(
                        neighbors,
                        key=lambda t: hypot(t[0] - victor.cell[0], t[1] - victor.cell[1]),
                    )
                    self._move(animal, safest, Action.FLEE)
                    return None
                loser.action = Action.FLEE
                if loser.next_cell is None:
                    loser_neighbors = self.habitat.land[loser.cell].neighbors
                    if loser_neighbors:
                        safest = max(
                            loser_neighbors,
                            key=lambda t: hypot(t[0] - victor.cell[0], t[1] - victor.cell[1]),
                        )
                        self._move(loser, safest, Action.FLEE)
                    else:
                        loser.busy = max(loser.busy, 0.5)
                return None

        if (
            animal.stamina < (0.60 if animal.action == Action.REST else 0.18)
            and max(animal.hunger, animal.thirst) < 0.89
        ):
            animal.action = Action.REST
            return None

        if (
            not rabbit
            and animal.thirst >= 0.44
            and animal.thirst + 0.10 >= animal.hunger
        ):
            water = self._water_routes.get(cell)
            if water == cell:
                animal.thirst = max(0.0, animal.thirst - 0.65)
                animal.action, animal.busy = Action.WATER, 1.2
                self.stats.drinks += 1
                if self.pools.drink(cell):
                    self._water_routes = self._freshwater_routes()
                return None
            if water is not None:
                self._move(animal, water, Action.DRINK)
                return None

        if rabbit and animal.hunger >= 0.36:

            def has_carrot(target: Cell) -> bool:
                plant = self.plants.get(target)
                return plant is not None and plant.stage == CarrotStage.RIPE

            food = self._route(cell, max(5, round(8 * animal.traits.vision)), has_carrot)
            if food == cell and self.plants[cell].harvest(self._range(5.0, 13.0)):
                animal.hunger = max(0.0, animal.hunger - 0.53)
                animal.action, animal.busy = Action.EAT, 0.9
                self.stats.carrots_eaten += 1
                return None
            if food is not None:
                self._move(animal, food, Action.FORAGE)
                return None

        looking_for_mate = False
        if not rabbit and animal.hunger >= 0.39:
            prey = self._catchable_prey(animal, occupants, population)
            if prey is not None:
                animal.hunger = max(0.0, animal.hunger - (0.65 if wolf else 0.55))
                animal.weight = min(1.70, animal.weight + 0.16)
                animal.action, animal.busy = Action.EAT, 2.2 if wolf else 2.0
                return prey
            if (
                animal.hunger >= 0.48
                and self.salmon.fish
                and (
                    cell in self.habitat.freshwater
                    or any(n in self.habitat.freshwater for n in neighbors)
                )
            ):
                px, pz = self.habitat.position(cell)
                if self.salmon.try_catch_near(px, pz):
                    animal.hunger = max(0.0, animal.hunger - 0.42)
                    animal.weight = min(1.70, animal.weight + 0.12)
                    animal.action, animal.busy = Action.EAT, 1.8
                    return None

            if animal.urge >= 0.70 and animal.hunger < 0.56 and animal.thirst < 0.56:
                looking_for_mate = True
                if self._seek_mate(
                    animal, occupants, population, species_grid=species_grid
                ):
                    return None

            if self.carrion.remains:

                def nearby_remains(target: Cell) -> bool:
                    portions = self.carrion.remains.get(target, ())
                    return bool(portions) and (
                        abs(cell[0] - target[0]) + abs(cell[1] - target[1]) <= 5
                        or any(portion.source == Remains.RABBIT for portion in portions)
                    )

                remains = self._route(cell, 8, nearby_remains)
                if remains == cell:
                    source = self.carrion.consume(cell)
                    if source is not None:
                        fish = source == Remains.FISH
                        animal.hunger = max(
                            0.0, animal.hunger - (0.24 if fish else 0.32)
                        )
                        animal.weight = min(
                            1.70, animal.weight + (0.055 if fish else 0.085)
                        )
                        animal.action, animal.busy = Action.EAT_CARRION, 1.6
                        return None
                elif remains is not None:
                    self._move(animal, remains, Action.SCAVENGE)
                    return None

            frost = self._seasonal_frost()
            rabbit_floor = max(28, min(70, len(self.plants) // 24))
            fox_floor = max(20, min(26, len(self.plants) // 65))
            critical_rabbits = len(self.habitat.land) >= 400 and population[Species.RABBIT] <= 12
            can_hunt_rabbits = (
                (not wolf)
                or (
                    not critical_rabbits
                    and (population[Species.RABBIT] > rabbit_floor or animal.hunger >= 0.84)
                )
            )
            if (
                not wolf
                and len(self.habitat.land) >= 400
                and population[Species.RABBIT] < 36
                and self.berries.total_ripe > 0
                and animal.hunger < 0.72
            ):
                can_hunt_rabbits = False
            can_hunt_foxes = wolf and animal.hunger >= 0.80 and population[Species.FOX] >= fox_floor

            def senses_prey(target: Cell) -> bool:
                dist = abs(cell[0] - target[0]) + abs(cell[1] - target[1])
                if target == cell:
                    return False
                for other in occupants.get(target, ()):
                    if other.sheltered:
                        continue
                    if other.species == Species.RABBIT and can_hunt_rabbits:
                        stealth = self._stealth_offset(other, frost)
                        if dist <= max(1, 14 + int(5 * animal.traits.boldness) + stealth):
                            return True
                    elif other.species == Species.FOX and can_hunt_foxes:
                        return True
                return False

            max_hunt_r = max(8, round((14 + 5 * animal.traits.boldness) * animal.traits.vision))
            has_prey_nearby = True
            if species_grid is not None:
                sbx, sbz = cell[0] // 8, cell[1] // 8
                r_buck = (max_hunt_r + 7) // 8
                prey_species = ((Species.RABBIT,) if can_hunt_rabbits else ()) + (
                    (Species.FOX,) if can_hunt_foxes else ()
                )
                has_prey_nearby = any(
                    (not o.sheltered) and o.id in self.animals and abs(cell[0] - o.cell[0]) + abs(cell[1] - o.cell[1]) <= max_hunt_r
                    for sp in prey_species
                    for gx in range(sbx - r_buck, sbx + r_buck + 1)
                    for gz in range(sbz - r_buck, sbz + r_buck + 1)
                    for o in species_grid.get((sp, gx, gz), ())
                )
            if has_prey_nearby:
                prey_route = self._route(cell, max(3, round(5 * animal.traits.vision)), senses_prey)
                if prey_route is not None:
                    action = Action.HUNT if senses_prey(prey_route) else Action.STALK
                    self._move(animal, prey_route, action)
                    return None
                prey_route = self._route(
                    cell,
                    max_hunt_r,
                    senses_prey,
                )
                if prey_route is not None:
                    self._move(animal, prey_route, Action.HUNT)
                    return None

            if not wolf and self.berries.bushes and animal.hunger >= 0.42:
                berry_cell = self._route(
                    cell,
                    6,
                    lambda t: t in self.berries.bushes and self.berries.bushes[t].berries > 0,
                )
                if berry_cell == cell and self.berries.harvest(cell):
                    animal.hunger = max(0.0, animal.hunger - 0.34)
                    animal.weight = min(1.70, animal.weight + 0.06)
                    animal.action, animal.busy = Action.EAT, 1.1
                    return None
                if berry_cell is not None:
                    self._move(animal, berry_cell, Action.FORAGE)
                    return None

            if wolf and neighbors and wolves:
                pack_cands = (
                    wolves_by_lineage.get(animal.lineage_id, ())
                    if wolves_by_lineage is not None
                    else [w for w in wolves if w.lineage_id == animal.lineage_id]
                )
                hunter = next(
                    (
                        w
                        for w in pack_cands
                        if w.id != animal.id
                        and not w.sheltered
                        and w.action in (Action.HUNT, Action.STALK)
                        and 2 <= abs(w.cell[0] - cell[0]) + abs(w.cell[1] - cell[1]) <= 12
                    ),
                    None,
                )
                if hunter is not None:
                    step_cell = min(
                        neighbors,
                        key=lambda n: (
                            hypot(n[0] - hunter.cell[0], n[1] - hunter.cell[1]),
                            n == animal.previous_cell,
                        ),
                    )
                    self._move(animal, step_cell, Action.HUNT)
                    return None

            if len(self.habitat.land) >= 400 and animal.hunger >= 0.54 and neighbors:
                my_island = self.habitat.island_of(cell)
                scent_target: Cell | None = None
                scent_action = Action.HUNT
                best_dist = 64.0
                if can_hunt_rabbits:
                    if species_grid is not None:
                        sbx, sbz = cell[0] // 8, cell[1] // 8
                        rb_cands = [
                            o
                            for gx in range(sbx - 8, sbx + 9)
                            for gz in range(sbz - 8, sbz + 9)
                            for o in species_grid.get((Species.RABBIT, gx, gz), ())
                        ]
                    else:
                        rb_cands = [
                            o for o in self.animals.values() if o.species == Species.RABBIT
                        ]
                    for target_prey in rb_cands:
                        if (
                            target_prey.sheltered
                            or target_prey.id not in self.animals
                            or self.habitat.island_of(target_prey.cell) != my_island
                        ):
                            continue
                        d = hypot(target_prey.cell[0] - cell[0], target_prey.cell[1] - cell[1])
                        if d <= best_dist:
                            best_dist = d
                            scent_target = target_prey.cell
                if not wolf and self.berries.bushes:
                    for bcell, bush in self.berries.bushes.items():
                        if bush.berries <= 0 or self.habitat.island_of(bcell) != my_island:
                            continue
                        d = hypot(bcell[0] - cell[0], bcell[1] - cell[1])
                        if d <= 48.0 and d < best_dist:
                            best_dist = d
                            scent_target = bcell
                            scent_action = Action.FORAGE
                if scent_target is not None:
                    step_cell = min(
                        neighbors,
                        key=lambda n: (
                            hypot(n[0] - scent_target[0], n[1] - scent_target[1]),
                            n == animal.previous_cell,
                        ),
                    )
                    self._move(animal, step_cell, scent_action)
                    return None

        if self._seek_birth_site(animal, occupants):
            return None

        if not looking_for_mate and self._seek_mate(
            animal, occupants, population, species_grid=species_grid
        ):
            return None

        if (
            not animal.adult
            and animal.mother_id is not None
            and neighbors
            and max(animal.hunger, animal.thirst) < 0.65
        ):
            mother = self.animals.get(animal.mother_id)
            if (
                mother is not None
                and not mother.sheltered
                and self.habitat.island_of(mother.cell) == self.habitat.island_of(cell)
            ):
                dist = abs(mother.cell[0] - cell[0]) + abs(mother.cell[1] - cell[1])
                if 3 <= dist <= 24 and self.rng.random() < 0.72:
                    toward = min(
                        neighbors,
                        key=lambda t: (
                            hypot(t[0] - mother.cell[0], t[1] - mother.cell[1]),
                            t == animal.previous_cell,
                        ),
                    )
                    self._move(animal, toward, Action.ROAM)
                    return None

        if (
            animal.bond_partner_id is not None
            and neighbors
            and max(animal.hunger, animal.thirst) < 0.60
        ):
            mate = self.animals.get(animal.bond_partner_id)
            if (
                mate is not None
                and not mate.sheltered
                and self.habitat.island_of(mate.cell) == self.habitat.island_of(cell)
            ):
                dist = abs(mate.cell[0] - cell[0]) + abs(mate.cell[1] - cell[1])
                if 5 <= dist <= 28 and self.rng.random() < 0.55:
                    toward = min(
                        neighbors,
                        key=lambda t: (
                            hypot(t[0] - mate.cell[0], t[1] - mate.cell[1]),
                            t == animal.previous_cell,
                        ),
                    )
                    self._move(animal, toward, Action.ROAM)
                    return None

        if wolf and wolves and neighbors and self.rng.random() < 0.42:
            pack_cands = (
                wolves_by_lineage.get(animal.lineage_id, wolves)
                if wolves_by_lineage is not None
                else wolves
            )
            packmate = next((w for w in pack_cands if w.id != animal.id), None)
            if packmate is None:
                packmate = next((w for w in wolves if w.id != animal.id), None)
            if packmate is not None and abs(packmate.cell[0] - cell[0]) + abs(packmate.cell[1] - cell[1]) > 6:
                toward = min(
                    neighbors,
                    key=lambda t: abs(t[0] - packmate.cell[0]) + abs(t[1] - packmate.cell[1]),
                )
                self._move(animal, toward, Action.ROAM)
                return None

        # Multi-island strait crossing: bold explorers wade shoals; frosty straits freeze in winter
        strait_dests = self.habitat.strait_links.get(cell)
        if (
            strait_dests
            and max(animal.hunger, animal.thirst) < 0.55
            and animal.mate_traits is None
            and (rabbit or any(d in self._water_routes for d in strait_dests))
            and (self._seasonal_frost() >= 0.42 or animal.traits.boldness >= 0.44)
            and self.rng.random() < 0.28
        ):
            self._move(animal, self._choice(strait_dests), Action.ROAM)
            return None

        if rabbit and self.burrows and neighbors and self.rng.random() < 0.42:
            island = self.habitat.island_ids.get(cell)
            island_burrows = self._burrows_for_island(island)
            if island_burrows:
                nearest = min(
                    island_burrows,
                    key=lambda b: abs(b[0] - cell[0]) + abs(b[1] - cell[1]),
                )
                dist = abs(nearest[0] - cell[0]) + abs(nearest[1] - cell[1])
                if 6 <= dist <= 14:
                    toward = min(
                        neighbors,
                        key=lambda t: abs(t[0] - nearest[0]) + abs(t[1] - nearest[1]),
                    )
                    self._move(animal, toward, Action.ROAM)
                    return None
        if not neighbors or self.rng.random() < 0.25:
            animal.action, animal.busy = Action.ROAM, self._range(0.25, 1.20)
            return None
        onward = [target for target in neighbors if target != animal.previous_cell]
        if (
            len(self.habitat.land) >= 400
            and self.habitat.land[cell].elevation > 20.0
            and self.rng.random() < 0.65
        ):
            downhill = min(
                onward or neighbors,
                key=lambda n: self.habitat.land[n].elevation,
            )
            if self.habitat.land[downhill].elevation < self.habitat.land[cell].elevation:
                self._move(animal, downhill, Action.ROAM)
                return None
        if (
            onward
            and animal.previous_cell is not None
            and animal.previous_cell != cell
            and self.rng.random() < 0.64
        ):
            pdx = cell[0] - animal.previous_cell[0]
            pdz = cell[1] - animal.previous_cell[1]
            forward = [
                target
                for target in onward
                if (target[0] - cell[0]) * pdx + (target[1] - cell[1]) * pdz > 0
            ]
            if forward:
                self._move(animal, self._choice(forward), Action.ROAM)
                return None
        self._move(animal, self._choice(onward or neighbors), Action.ROAM)
        return None

    def _catchable_prey(
        self,
        predator: Animal,
        occupants: dict[Cell, list[Animal]],
        population: Counter[Species] | None = None,
    ) -> Animal | None:
        cell = predator.cell
        wolf = predator.species == Species.WOLF
        rabbit_floor = max(28, min(70, len(self.plants) // 24))
        fox_floor = max(20, min(26, len(self.plants) // 65))
        can_fox = (
            wolf
            and population is not None
            and predator.hunger >= 0.80
            and population[Species.FOX] >= fox_floor
        )
        critical_rabbits = (
            population is not None
            and len(self.habitat.land) >= 400
            and population[Species.RABBIT] <= 12
        )
        can_rabbit = (
            (not wolf)
            or population is None
            or (
                not critical_rabbits
                and (population[Species.RABBIT] > rabbit_floor or predator.hunger >= 0.84)
            )
        )
        if (
            not wolf
            and len(self.habitat.land) >= 400
            and population is not None
            and population[Species.RABBIT] < 36
            and self.berries.total_ripe > 0
            and predator.hunger < 0.72
        ):
            can_rabbit = False
        for target in (cell, *self.habitat.land[cell].neighbors):
            for prey in occupants.get(target, ()):
                if prey.sheltered:
                    continue
                if prey.species == Species.RABBIT and can_rabbit:
                    pass
                elif prey.species == Species.FOX and can_fox:
                    pass
                else:
                    continue
                if target == cell and prey.progress <= 0.44:
                    return prey
                if prey.next_cell == cell and prey.progress >= 0.60:
                    return prey
        return None

    def _seek_mate(
        self,
        animal: Animal,
        occupants: dict[Cell, list[Animal]],
        population: Counter[Species],
        *,
        species_grid: dict[tuple[Species, int, int], list[Animal]] | None = None,
    ) -> bool:
        if (
            not animal.receptive
            or population[animal.species] >= RULES[animal.species].maximum_population
        ):
            return False
        cell = animal.cell
        fox = animal.species in (Species.FOX, Species.WOLF)
        mate_radius = 21 if fox else 9

        def _long_range_mate_step() -> bool:
            neighbors = self.habitat.land[cell].neighbors
            if not neighbors or len(self.habitat.land) < 400:
                return False
            low_density = (
                (animal.species == Species.FOX and population[Species.FOX] <= 24)
                or (animal.species == Species.WOLF and population[Species.WOLF] <= 14)
                or (animal.species == Species.RABBIT and population[Species.RABBIT] <= 45)
            )
            if not low_density:
                return False
            my_island = self.habitat.island_of(cell)
            if species_grid is not None:
                sbx, sbz = cell[0] // 8, cell[1] // 8
                r_buck = 8
                cands = [
                    o
                    for gx in range(sbx - r_buck, sbx + r_buck + 1)
                    for gz in range(sbz - r_buck, sbz + r_buck + 1)
                    for o in species_grid.get((animal.species, gx, gz), ())
                ]
            else:
                cands = [o for o in self.animals.values() if o.species == animal.species]
            best: Animal | None = None
            best_dist = 65.0
            for other in cands:
                if (
                    other.id == animal.id
                    or other.sex == animal.sex
                    or not other.receptive
                    or other.busy > 0
                    or other.id not in self.animals
                    or self.habitat.island_of(other.cell) != my_island
                ):
                    continue
                female, male = (
                    (other, animal) if other.sex == Sex.FEMALE else (animal, other)
                )
                if male.hunger >= 0.55 + female.traits.sociability * 0.10:
                    continue
                dist = hypot(other.cell[0] - cell[0], other.cell[1] - cell[1])
                if dist <= best_dist:
                    best_dist = dist
                    best = other
            if best is None:
                return False
            step_cell = min(
                neighbors,
                key=lambda n: (
                    hypot(n[0] - best.cell[0], n[1] - best.cell[1]),
                    n == animal.previous_cell,
                ),
            )
            self._move(animal, step_cell, Action.MATE)
            return True

        if species_grid is not None:
            sbx, sbz = cell[0] // 8, cell[1] // 8
            r_buck = (mate_radius + 7) // 8
            if not any(
                o.sex != animal.sex
                and o.receptive
                and o.busy <= 0
                and o.id in self.animals
                and abs(cell[0] - o.cell[0]) + abs(cell[1] - o.cell[1]) <= mate_radius
                for gx in range(sbx - r_buck, sbx + r_buck + 1)
                for gz in range(sbz - r_buck, sbz + r_buck + 1)
                for o in species_grid.get((animal.species, gx, gz), ())
            ):
                return _long_range_mate_step()

        def partner_at(target: Cell) -> Animal | None:
            for other in occupants.get(target, ()):
                if (
                    other.species != animal.species
                    or other.sex == animal.sex
                    or not other.receptive
                    or other.busy > 0
                ):
                    continue
                if (
                    target == cell
                    and other.next_cell is not None
                    and (not fox or other.progress > 0.22)
                ):
                    continue
                female, male = (
                    (other, animal) if other.sex == Sex.FEMALE else (animal, other)
                )
                if male.hunger < 0.55 + female.traits.sociability * 0.10:
                    return other
            return None

        partner = partner_at(cell)
        if partner is not None:
            self._mate(animal, partner)
            return True
        if (
            fox
            and animal.sex == Sex.FEMALE
            and self._route(cell, 3, lambda target: partner_at(target) is not None)
            is not None
        ):
            animal.action = Action.CALL
            return True
        route = self._route(
            cell, 21 if fox else 9, lambda target: partner_at(target) is not None
        )
        if route is None:
            return _long_range_mate_step()
        self._move(animal, route, Action.MATE)
        return True

    def _burrow_open(self, cell: Cell, occupants: dict[Cell, list[Animal]]) -> bool:
        # Kits in their first few seconds are in the nest chamber. The entrance tunnel
        # limits the number of independently moving rabbits that can shelter here.
        return (
            cell in self.burrows
            and sum(
                other.sheltered and other.age >= NEWBORN_SHELTER_SECONDS
                for other in occupants.get(cell, ())
            )
            < BURROW_CAPACITY
        )

    def _seek_birth_site(
        self, animal: Animal, occupants: dict[Cell, list[Animal]]
    ) -> bool:
        if animal.mate_traits is None or max(animal.hunger, animal.thirst) >= 0.55:
            return False
        cell = animal.cell
        if animal.species == Species.RABBIT:
            if not self.burrows or animal.gestation > 7 or animal.shelter_cooldown > 0:
                return False
            nest = self._route(
                cell, 8, lambda location: self._burrow_open(location, occupants)
            )
            if nest == cell:
                animal.shelter_time = max(1.25, animal.gestation + 1.25)
                animal.action = Action.NURSERY
                self.stats.burrow_visits += 1
                return True
            if nest is not None:
                self._move(animal, nest, Action.SEEK_NURSERY)
                return True
            return False
        if not self.dens or animal.gestation > 13:
            return False
        den = self._route(cell, 14, self.dens.__contains__)
        if den == cell:
            animal.action = Action.NEST
            return True
        if den is not None:
            self._move(animal, den, Action.DEN)
            return True
        return False

    def _update_thumps(
        self, occupants: dict[Cell, list[Animal]], foxes: list[Animal]
    ) -> None:
        for cell, signal in tuple(self.thumps.items()):
            if self.ticks >= signal.tick + THUMP_TICKS:
                del self.thumps[cell]
        for fox in foxes:
            if fox.sheltered:
                continue
            x, z = fox.cell
            for dx, dz, distance in THUMP_OFFSETS:
                if distance > 3 - (fox.action == Action.STALK):
                    continue
                cell = x + dx, z + dz
                for rabbit in occupants.get(cell, ()):
                    if (
                        rabbit.species != Species.RABBIT
                        or rabbit.sheltered
                        or rabbit.next_cell is not None
                        or self.ticks < rabbit.last_thump + THUMP_COOLDOWN_TICKS
                        or distance
                        > 3
                        - (rabbit.traits.boldness >= 0.60)
                        - (fox.action == Action.STALK)
                    ):
                        continue
                    if cell not in self.thumps or self.thumps[cell].tick < self.ticks:
                        self.stats.thumps += 1
                        self.thumps[cell] = Thump(fox.cell, self.ticks)
                    rabbit.last_thump = self.ticks

    def _heard_thump(self, animal: Animal) -> Thump | None:
        x, z = animal.cell
        earshot = 2 if animal.traits.boldness >= 0.52 else 3
        latest = None
        for (sx, sz), signal in self.thumps.items():
            if (
                0 < abs(x - sx) + abs(z - sz) <= earshot
                and self.ticks < signal.tick + THUMP_TICKS
                and (latest is None or signal.tick > latest.tick)
            ):
                latest = signal
        return latest

    def _avoid_foxes(
        self,
        animal: Animal,
        occupants: dict[Cell, list[Animal]],
        foxes: list[Animal],
        *,
        predator_grid: dict[tuple[int, int], list[Animal]] | None = None,
    ) -> bool:
        if not foxes and not self.thumps and animal.action != Action.SEEK_BURROW:
            return False
        cell = animal.cell
        neighbors = self.habitat.land[cell].neighbors
        fear = 2 if animal.traits.boldness >= 0.60 else 3
        if predator_grid is not None:
            pbx, pbz = cell[0] // 4, cell[1] // 4
            pred_cands = [
                p
                for gx in (pbx - 1, pbx, pbx + 1)
                for gz in (pbz - 1, pbz, pbz + 1)
                for p in predator_grid.get((gx, gz), ())
            ]
        else:
            pred_cands = foxes
        threats = [
            fox.cell
            for fox in pred_cands
            if not fox.sheltered
            and abs(cell[0] - fox.cell[0]) + abs(cell[1] - fox.cell[1])
            <= fear - (fox.action == Action.STALK)
        ]
        if self.hawks is not None:
            for scell in self.hawks.stooping_cells():
                if abs(cell[0] - scell[0]) + abs(cell[1] - scell[1]) <= 3:
                    threats.append(scell)
        if (
            not threats
            and self.thumps
            and animal.hunger < 0.65
            and animal.stamina > 0.25
        ):
            signal = self._heard_thump(animal)
            if signal is not None and (
                signal.tick == animal.heard_thump
                or signal.tick - animal.heard_thump >= THUMP_TICKS * 2
            ):
                threats.append(signal.threat)
                if signal.tick > animal.heard_thump:
                    self.stats.warnings_heard += 1
                    animal.heard_thump = signal.tick
        if not threats and animal.action != Action.SEEK_BURROW:
            return False

        def danger_distance(target: Cell) -> float:
            return min(
                (hypot(target[0] - c, target[1] - r) for c, r in threats),
                default=10.0,
            )

        safe_steps = {
            target
            for target in neighbors
            if danger_distance(target) >= danger_distance(cell)
        }
        if self.burrows and animal.shelter_cooldown <= 0 and animal.hunger < 0.79:
            direction = self._route(
                cell,
                7,
                lambda location: self._burrow_open(location, occupants),
                safe_steps,
            )
            if direction == cell:
                animal.shelter_time = 5.0 + (1.0 - animal.traits.boldness) * 3.0
                animal.action = Action.BURROW
                self.stats.burrow_visits += 1
                animal.biography.escapes += 1
                if animal.biography.escapes in (1, 5):
                    animal.biography.note(f"Burrow escape #{animal.biography.escapes} at {int(self.time)}s")
                if animal.biography.escapes in (1, 3, 5):
                    self._record_story(
                        EventKind.CLOSE_ESCAPE,
                        animal,
                        f"{animal.name} bolted down a warren burrow just ahead of pursuit",
                        drama=3,
                    )
                return True
            if direction is not None and animal.stamina > 0.10:
                self._move(animal, direction, Action.SEEK_BURROW)
                return True
        if threats and safe_steps and animal.stamina > 0.10:
            safest = max(
                (target for target in neighbors if target in safe_steps),
                key=lambda target: (
                    danger_distance(target),
                    target != animal.previous_cell,
                ),
            )
            self._move(animal, safest, Action.FLEE)
            animal.biography.escapes += 1
            return True
        return False

    def _move(self, animal: Animal, next_cell: Cell, action: Action) -> None:
        animal.next_cell = next_cell
        animal.action = action

    def _mate(self, animal: Animal, partner: Animal) -> None:
        rules = RULES[animal.species]
        mother, father = (
            (animal, partner) if animal.sex == Sex.FEMALE else (partner, animal)
        )
        mother.gestation = rules.gestation
        mother.mate_traits = father.traits
        mother.mate_generation = father.generation
        mother.mate_id = father.id
        if mother.species in (Species.FOX, Species.WOLF):
            mother.bond_partner_id = father.id
            father.bond_partner_id = mother.id
        for parent in (mother, father):
            parent.next_cell = None
            parent.progress = 0.0
            parent.urge = 0.0
            parent.cooldown = rules.breeding_interval
            parent.busy = 1.5
            parent.action = Action.COURT
        if mother.species in (Species.WOLF, Species.FOX) or mother.biography.score() >= 2:
            self._record_story(
                EventKind.MATE_BOND,
                mother,
                f"{mother.name} paired with {father.name} ({father.clan_name})",
                drama=2,
                partner_id=father.id,
            )

    def _birth(self, mother: Animal, living: int) -> int:
        father_traits = mother.mate_traits
        father_id = mother.mate_id
        assert father_traits is not None
        child_gen = max(mother.generation, mother.mate_generation) + 1
        mother.mate_traits = None
        mother.mate_id = None
        litter_max = 3 if mother.species == Species.RABBIT else 2
        rules = RULES[mother.species]
        count = min(
            int(self._range(1, litter_max + 1)), rules.maximum_population - living
        )
        at_den = (
            mother.species in (Species.FOX, Species.WOLF)
            and mother.cell in self.dens
            and mother.progress == 0
        )
        at_nursery = (
            mother.species == Species.RABBIT
            and mother.sheltered
            and mother.cell in self.burrows
        )
        parent_pair = (mother.id, father_id) if father_id is not None else None
        for _ in range(count):
            if mother.species in (Species.FOX, Species.WOLF):
                males = sum(
                    1
                    for a in self.animals.values()
                    if a.species == mother.species and a.sex == Sex.MALE
                )
                females = sum(
                    1
                    for a in self.animals.values()
                    if a.species == mother.species and a.sex == Sex.FEMALE
                )
                total = males + females
                male_prob = (
                    max(0.20, min(0.80, 0.50 + 0.30 * (females - males) / total))
                    if total
                    else 0.50
                )
            else:
                male_prob = 0.50
            sex = Sex.MALE if self.rng.random() < male_prob else Sex.FEMALE
            young = self._add_animal(
                mother.species,
                sex,
                mother.cell,
                parents=(mother.traits, father_traits),
                generation=child_gen,
                lineage_id=mother.lineage_id or mother.id,
                parent_ids=parent_pair,
            )
            young.mother_id = mother.id
            self.clan_births[young.lineage_id] += 1
            mother.biography.offspring += 1
            if at_den or at_nursery:
                young.shelter_time = NEWBORN_SHELTER_SECONDS
                young.action = Action.NEST if at_den else Action.NURSERY
        if count and at_den:
            self.stats.den_litters += 1
        if count and at_nursery:
            self.stats.burrow_litters += 1
        self.stats.births[mother.species] += count
        if count and (child_gen >= 2 or mother.biography.score() >= 3 or at_den):
            self._record_story(
                EventKind.BIRTH,
                mother,
                f"{mother.name} raised {count} {'kit' if count == 1 else 'kits'} of gen {child_gen} in {mother.clan_name}",
                drama=3 if mother.biography.score() >= 4 else 2,
            )
        mother.hunger = min(0.96, mother.hunger + 0.09)
        return count
