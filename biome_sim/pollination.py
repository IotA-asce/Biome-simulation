"""The wildflower and bee colony loop, with its own deterministic random stream."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from math import hypot

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Cell, Habitat

WORKER_SPEED = 8.8
MAX_WORKERS_PER_HIVE = 6
MAX_FLOWERS = 340


class Bloom(StrEnum):
    BUD = "bud"
    OPEN = "open"
    SPENT = "spent"


@dataclass(slots=True)
class Flower:
    stage: Bloom = Bloom.BUD
    clock: float = 0.0
    nectar: float = 0.0
    pollinated: bool = False


@dataclass(slots=True)
class Hive:
    stores: float = 2.0
    cooldown: float = 9.0


@dataclass(slots=True)
class Worker:
    id: int
    home: Cell
    cell: Cell
    lifespan: float
    age: float = 0.0
    destination: Cell | None = None
    progress: float = 0.0
    nectar: float = 0.0
    pollen_from: Cell | None = None
    pause: float = 0.0


class Pollination:
    def __init__(
        self,
        habitat: Habitat,
        seed: int,
        occupied: frozenset[Cell],
        *,
        populate: bool = True,
    ):
        self.habitat = habitat
        self.rng = Mulberry32(seed ^ 0x464C4F52)
        self.flowers: dict[Cell, Flower] = {}
        self.hives: dict[Cell, Hive] = {}
        self.workers: dict[int, Worker] = {}
        self.transfers = 0
        self.hatches = 0
        self.spread = 0
        self._next_id = 1
        self._available = frozenset(
            cell
            for cell, soil in habitat.land.items()
            if soil.fertile and cell not in occupied
        )
        if populate:
            self._populate()

    def _random(self, low: float, high: float) -> float:
        return low + (high - low) * self.rng.random()

    def _populate(self) -> None:
        sites = sorted(self._available)
        sites.sort(key=lambda cell: self.rng.random())
        hive_limit = min(12, max(1, len(sites) // 200))
        for cell in sites:
            if any(hypot(cell[0] - col, cell[1] - row) < 14 for col, row in self.hives):
                continue
            meadow = [
                site
                for site in sites
                if site != cell
                and site not in self.hives
                and site not in self.flowers
                and hypot(site[0] - cell[0], site[1] - cell[1]) <= 9
            ]
            if len(meadow) < 5:
                continue
            self.hives[cell] = Hive()
            for i, site in enumerate(meadow[:12]):
                self.flowers[site] = (
                    Flower(Bloom.OPEN, self._random(16, 36), self._random(0.45, 0.95))
                    if i % 2 == 0
                    else Flower(clock=self._random(2, 19))
                )
            for _ in range(3):
                self._add_worker(cell, age=self._random(0, 55))
            if len(self.hives) >= hive_limit:
                break

    def _add_worker(self, home: Cell, age: float = 0) -> Worker:
        worker = Worker(self._next_id, home, home, self._random(112, 225), age=age)
        self._next_id += 1
        self.workers[worker.id] = worker
        return worker

    def step(
        self, dt: float, warmth: float, moisture: float, rain: float, daylight: float
    ) -> None:
        for cell, plant in tuple(self.flowers.items()):
            if plant.stage == Bloom.BUD:
                dampness = self.habitat.land[cell].moisture + moisture
                if warmth >= 0.36 and 0.32 <= dampness <= 0.91:
                    plant.clock -= dt * (0.65 + warmth)
                    if plant.clock <= 0:
                        plant.stage, plant.clock, plant.nectar = (
                            Bloom.OPEN,
                            self._random(32, 51),
                            0.53,
                        )
            elif plant.stage == Bloom.OPEN:
                plant.clock -= dt
                plant.nectar = min(1.0, plant.nectar + dt * (0.013 + warmth * 0.008))
                if plant.clock <= 0:
                    plant.stage, plant.clock, plant.nectar = Bloom.SPENT, 7.0, 0.0
                    if plant.pollinated:
                        self._scatter(cell)
            else:
                plant.clock -= dt
                if plant.clock <= 0:
                    plant.stage, plant.clock, plant.pollinated = (
                        Bloom.BUD,
                        self._random(12, 28),
                        False,
                    )

        can_fly = rain < 0.33 and warmth >= 0.36 and daylight >= 0.25
        blooms = [
            cell
            for cell, plant in self.flowers.items()
            if plant.stage == Bloom.OPEN and plant.nectar > 0.10
        ]
        population: Counter[Cell] = Counter()
        for worker in tuple(self.workers.values()):
            worker.age += dt
            if worker.age >= worker.lifespan:
                del self.workers[worker.id]
                continue
            population[worker.home] += 1
            self._forage(worker, blooms, dt, can_fly)

        for cell, hive in self.hives.items():
            hive.cooldown = max(0, hive.cooldown - dt)
            if (
                hive.cooldown == 0
                and hive.stores >= 1.6
                and population[cell] < MAX_WORKERS_PER_HIVE
            ):
                hive.stores -= 1.6
                hive.cooldown = 13.0
                self._add_worker(cell)
                self.hatches += 1

    def _scatter(self, source: Cell) -> None:
        if len(self.flowers) >= MAX_FLOWERS:
            return
        sites = [
            cell
            for cell in self.habitat.land[source].neighbors
            if cell in self._available
            and cell not in self.flowers
            and cell not in self.hives
        ]
        if sites:
            target = sites[int(self.rng.random() * len(sites))]
            self.flowers[target] = Flower(clock=self._random(13, 24))
            self.spread += 1

    def _forage(
        self, worker: Worker, blooms: list[Cell], dt: float, can_fly: bool
    ) -> None:
        if worker.destination is not None:
            start, end = worker.cell, worker.destination
            distance = hypot(end[0] - start[0], end[1] - start[1]) * self.habitat.step
            worker.progress += dt * WORKER_SPEED / distance
            if worker.progress < 1.0:
                return
            worker.cell, worker.destination, worker.progress = end, None, 0.0
            self._land(worker, can_fly)
            return
        if worker.pause > 0:
            worker.pause = max(0.0, worker.pause - dt)
            return
        if not can_fly or worker.nectar >= 0.62:
            if worker.cell != worker.home:
                worker.destination = worker.home
            return
        x, z = worker.cell
        candidates = [
            target
            for target in blooms
            if target != worker.cell
            and self.flowers[target].nectar > 0.10
            and hypot(target[0] - worker.home[0], target[1] - worker.home[1]) <= 15
        ]
        if candidates:
            worker.destination = min(
                candidates,
                key=lambda target: (
                    hypot(target[0] - x, target[1] - z)
                    - self.flowers[target].nectar * 1.7,
                    target,
                ),
            )
        elif worker.cell != worker.home:
            worker.destination = worker.home

    def _land(self, worker: Worker, can_fly: bool) -> None:
        if worker.cell == worker.home:
            hive = self.hives[worker.home]
            hive.stores = min(8.0, hive.stores + worker.nectar)
            worker.nectar = 0.0
            worker.pause = 0.6
            return
        flower = self.flowers.get(worker.cell)
        if not can_fly or flower is None or flower.stage != Bloom.OPEN:
            return
        taken = min(flower.nectar, 0.36, 1.0 - worker.nectar)
        worker.nectar += taken
        flower.nectar -= taken
        if (
            worker.pollen_from is not None
            and worker.pollen_from != worker.cell
            and not flower.pollinated
        ):
            flower.pollinated = True
            self.transfers += 1
        worker.pollen_from = worker.cell
        worker.pause = 0.6
