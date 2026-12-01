"""Pond insects and frogs share the rain-fed pool's water cycle."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum
from math import atan2, cos, hypot, sin, tau

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell, Habitat
from biome_sim.rainwater import RainPools

Point = tuple[float, float]
MAX_FROGS = 10
MAX_INSECTS = 12.0


class BroodStage(StrEnum):
    EGGS = "eggs"
    TADPOLES = "tadpoles"


@dataclass(slots=True)
class Frog:
    id: int
    female: bool
    origin: Point
    target: Point
    age: float
    lifespan: float
    hunger: float
    hop: float = 1.0
    rest: float = 0.0
    yaw: float = 0.0
    sheltered: bool = False


@dataclass(slots=True)
class Brood:
    size: int
    stage: BroodStage = BroodStage.EGGS
    progress: float = 0.0
    dry_time: float = 0.0


@dataclass(slots=True)
class Wetland:
    center: Point
    frogs: list[Frog] = field(default_factory=list)
    insects: float = 6.0
    brood: Brood | None = None
    cooldown: float = 20.0


@dataclass(slots=True)
class Migration:
    frog: Frog
    destination: Cell
    path: deque[Point]


class WetlandFrogs:
    def __init__(self, habitat: Habitat, pools: RainPools, seed: int):
        self.pools = pools
        self.habitat = habitat
        self.rng = Mulberry32(seed ^ 0x46524F47)
        self.sites = {cell: Wetland(habitat.position(cell)) for cell in pools.basins}
        self.next_id = 1
        self.spawns = 0
        self.hatched = 0
        self.metamorphosed = 0
        self.dried = 0
        self.meals = 0
        self.deaths = 0
        self.arrivals = 0
        self.migration: Migration | None = None
        self._migration_delay = 36.0
        for site in self.sites.values():
            for female in (True, False, True, False):
                self._add(site, female, age=self._random(34, 105))

    @property
    def living(self) -> int:
        return sum(len(site.frogs) for site in self.sites.values()) + (
            self.migration is not None
        )

    @property
    def tadpoles(self) -> int:
        return sum(
            site.brood.size
            for site in self.sites.values()
            if site.brood is not None and site.brood.stage == BroodStage.TADPOLES
        )

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _near(self, center: Point, inner: float, outer: float) -> Point:
        angle = self._random(0.0, tau)
        radius = self._random(inner, outer)
        return center[0] + radius * sin(angle), center[1] + radius * cos(angle)

    def _add(self, site: Wetland, female: bool, *, age: float = 0.0) -> None:
        point = self._near(site.center, 1.3, 2.5)
        site.frogs.append(
            Frog(
                self.next_id,
                female,
                point,
                point,
                age,
                self._random(290, 460),
                self._random(0.17, 0.36),
                rest=self._random(0.2, 2.5),
                yaw=self._random(0.0, tau),
            )
        )
        self.next_id += 1

    def step(self, dt: float, warmth: float, rain: float, light: float) -> None:
        for cell, site in self.sites.items():
            fill = self.pools.basins[cell].fill
            production = (0.06 + 0.14 * fill) * (0.75 + 0.48 * warmth)
            if fill < 0.15:
                production = -0.08
            site.insects = min(MAX_INSECTS, max(0.0, site.insects + dt * production))
            site.cooldown = max(0.0, site.cooldown - dt)
            for frog in site.frogs:
                self._adult(site, frog, dt, fill, warmth, rain, light)
            alive = [
                frog
                for frog in site.frogs
                if frog.age < frog.lifespan and frog.hunger < 1
            ]
            self.deaths += len(site.frogs) - len(alive)
            site.frogs = alive
            if site.brood is not None:
                self._brood(site, dt, fill, warmth)
            elif (
                site.cooldown <= 0
                and len(alive) <= MAX_FROGS - 3
                and site.insects >= 1.5
                and fill >= 0.43
                and warmth >= 0.30
            ):
                self._spawn(site)
        self._disperse(dt, rain)

    def _adult(
        self,
        site: Wetland,
        frog: Frog,
        dt: float,
        fill: float,
        warmth: float,
        rain: float,
        light: float,
    ) -> None:
        frog.age += dt
        if frog.age >= frog.lifespan or frog.hunger >= 1:
            return
        frog.sheltered = frog.hop >= 1 and fill < 0.075 and rain < 0.24
        frog.hunger += dt * (0.0017 if frog.sheltered else 0.0041 + 0.0013 * warmth)
        if frog.hop < 1.0:
            frog.hop = min(1.0, frog.hop + dt * 1.72)
            return
        if frog.sheltered:
            return
        if frog.age >= 7 and frog.hunger >= 0.37 and site.insects >= 1:
            site.insects -= 1.0
            frog.hunger = max(0.0, frog.hunger - 0.47)
            self.meals += 1
        frog.rest -= dt
        if frog.rest > 0:
            return
        goal = self._near(site.center, 0.65 if rain > 0.5 else 1.3, 3.1)
        x, z = frog.target
        dx, dz = goal[0] - x, goal[1] - z
        distance = hypot(dx, dz)
        length = min(1.0, self._random(0.65, 1.42) / max(0.1, distance))
        self._hop_toward(frog, (x + dx * length, z + dz * length))
        frog.rest = self._random(1.2, 4.7) + light * 1.15

    @staticmethod
    def _hop_toward(frog: Frog, goal: Point) -> None:
        x, z = frog.target
        frog.origin, frog.target = frog.target, goal
        frog.yaw = atan2(goal[0] - x, goal[1] - z)
        frog.hop = 0.0

    def _spawn(self, site: Wetland) -> None:
        ready = [frog for frog in site.frogs if frog.age >= 30 and frog.hunger < 0.65]
        female = next((frog for frog in ready if frog.female), None)
        male = next((frog for frog in ready if not frog.female), None)
        if female is None or male is None:
            return
        size = min(MAX_FROGS - len(site.frogs), int(self._random(3, 6)))
        site.brood = Brood(size)
        site.cooldown = self._random(49, 67)
        female.hunger += 0.10
        male.hunger += 0.06
        self.spawns += 1

    def _brood(self, site: Wetland, dt: float, fill: float, warmth: float) -> None:
        brood = site.brood
        assert brood is not None
        if fill < 0.08:
            brood.dry_time += dt
            if brood.dry_time >= 3:
                self.dried += brood.size
                site.brood = None
            return
        brood.dry_time = 0.0
        if fill < 0.14:
            return
        brood.progress += dt * (0.54 + 0.69 * warmth + 0.18 * fill)
        if brood.stage == BroodStage.EGGS and brood.progress >= 10.5:
            brood.stage = BroodStage.TADPOLES
            brood.progress = 0.0
            self.hatched += brood.size
        elif brood.stage == BroodStage.TADPOLES and brood.progress >= 23.0:
            for _ in range(min(brood.size, MAX_FROGS - len(site.frogs))):
                females = sum(1 for f in site.frogs if f.female)
                males = len(site.frogs) - females
                female_prob = max(
                    0.25,
                    min(0.75, 0.50 + 0.25 * (males - females) / max(1, len(site.frogs))),
                )
                self._add(site, self.rng.random() < female_prob)
                self.metamorphosed += 1
            site.brood = None

    def _land_route(self, start: Cell, target: Cell) -> deque[Point]:
        queue = deque([(start, 0)])
        previous: dict[Cell, Cell] = {start: start}
        while queue:
            cell, distance = queue.popleft()
            if cell == target:
                path: deque[Point] = deque()
                while cell != start:
                    path.appendleft(self.habitat.position(cell))
                    cell = previous[cell]
                return path
            if distance == 43:
                continue
            for neighbor in self.habitat.land[cell].neighbors:
                if neighbor not in previous:
                    previous[neighbor] = cell
                    queue.append((neighbor, distance + 1))
        return deque()

    def _disperse(self, dt: float, rain: float) -> None:
        if self.migration is not None:
            trip = self.migration
            frog = trip.frog
            frog.age += dt
            frog.hunger += dt * 0.0034
            if frog.age >= frog.lifespan or frog.hunger >= 1:
                self.deaths += 1
                self.migration = None
            elif frog.hop < 1:
                frog.hop = min(1.0, frog.hop + dt * 1.72)
            elif trip.path:
                self._hop_toward(frog, trip.path.popleft())
            else:
                self.sites[trip.destination].frogs.append(frog)
                self.arrivals += 1
                self.migration = None
            return

        self._migration_delay -= dt
        if self._migration_delay > 0:
            return
        self._migration_delay = 12
        if rain < 0.14:
            return
        for target, destination in self.sites.items():
            brood_size = destination.brood.size if destination.brood else 0
            if (
                len(destination.frogs) + brood_size >= MAX_FROGS
                or self.pools.basins[target].fill < 0.24
            ):
                continue
            sexes = {frog.female for frog in destination.frogs}
            for origin, source in self.sites.items():
                if origin == target or len(source.frogs) < 5:
                    continue
                for female in (True, False):
                    if female in sexes:
                        continue
                    eligible = [
                        frog
                        for frog in source.frogs
                        if frog.female == female
                        and 31 <= frog.age < frog.lifespan - 95
                        and frog.hunger < 0.34
                        and not frog.sheltered
                        and frog.hop >= 1
                    ]
                    if len(eligible) < 2:
                        continue
                    route = self._land_route(origin, target)
                    if route:
                        frog = min(eligible, key=lambda frog: frog.age)
                        source.frogs.remove(frog)
                        route.appendleft(source.center)
                        self._hop_toward(frog, route.popleft())
                        self.migration = Migration(frog, target, route)
                        return
