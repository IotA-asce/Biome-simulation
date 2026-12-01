"""Emergent Story Director camera and protagonist curator."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, sin

from biome_sim.life import Action, Animal, LifeSimulation, Species
from biome_sim.render.models import motion
from biome_sim.story import EventKind
from biome_sim.terrain.terrain import Terrain

DIRECTOR_CUT_KINDS = frozenset(
    {
        EventKind.PACK_HUNT,
        EventKind.TERRITORY_CLASH,
        EventKind.STRAIT_CROSSING,
        EventKind.WILDFIRE_FLIGHT,
        EventKind.APEX_HUNT,
        EventKind.BIRTH,
    }
)


@dataclass(frozen=True, slots=True)
class CameraGoal:
    target: tuple[float, float, float]
    distance: float
    pitch: float
    yaw: float | None = None
    banner: str = ""


@dataclass(slots=True)
class StoryDirector:
    active: bool = False
    protagonist_id: int | None = None
    dwell_seconds: float = 0.0
    min_dwell: float = 14.0
    max_dwell: float = 24.0
    passing_hold: float = 0.0
    last_position: tuple[float, float, float] | None = None
    last_passing_name: str = ""
    last_passing_clan: str = ""
    last_passing_lineage: int = 0
    last_passing_id: int | None = None
    last_seen_tick: int = 0
    recent_ids: list[int] = field(default_factory=list)

    def reset(self) -> None:
        self.active = False
        self.protagonist_id = None
        self.dwell_seconds = 0.0
        self.passing_hold = 0.0
        self.last_position = None
        self.last_passing_name = ""
        self.last_passing_clan = ""
        self.last_passing_lineage = 0
        self.last_passing_id = None
        self.last_seen_tick = 0
        self.recent_ids.clear()

    def _record_recent(self, animal_id: int) -> None:
        if animal_id in self.recent_ids:
            self.recent_ids.remove(animal_id)
        self.recent_ids.append(animal_id)
        if len(self.recent_ids) > 6:
            del self.recent_ids[:-6]

    def score_candidate(self, sim: LifeSimulation, animal: Animal) -> float:
        score = animal.biography.score() * 2.2
        if animal.species == Species.WOLF:
            score += 4.5
        elif animal.species == Species.FOX:
            score += 3.5
        else:
            score += 1.5

        if animal.bond_partner_id is not None and animal.bond_partner_id in sim.animals:
            score += 2.5
        if any(other.mother_id == animal.id for other in sim.animals.values()):
            score += 1.8
        if animal.mother_id is not None and animal.mother_id in sim.animals:
            score += 1.2

        if animal.action in (
            Action.HUNT,
            Action.STALK,
            Action.FLEE,
            Action.COURT,
            Action.CALL,
        ):
            score += 3.0
        elif animal.action in (Action.FORAGE, Action.MATE, Action.DEN):
            score += 1.0

        cutoff = sim.ticks - 400
        recent_actor_events = sum(
            1
            for ev in sim.story.events
            if ev.tick >= cutoff and (ev.actor_id == animal.id or ev.partner_id == animal.id)
        )
        score += 1.5 * min(4, recent_actor_events)

        if animal.sheltered:
            score -= 8.0
        if animal.id in self.recent_ids[-3:]:
            score -= 4.0
        return score

    def cast_list(self, sim: LifeSimulation) -> list[Animal]:
        living = list(sim.animals.values())
        if not living:
            return []
        visible = [a for a in living if not a.sheltered]
        pool = visible or living
        return sorted(pool, key=lambda a: (-self.score_candidate(sim, a), a.id))

    def pick_heir(
        self, sim: LifeSimulation, fallen_id: int, lineage_id: int
    ) -> Animal | None:
        visible = [a for a in sim.animals.values() if not a.sheltered]
        pool = visible or list(sim.animals.values())
        if not pool:
            return None

        offspring = [
            a
            for a in pool
            if a.mother_id == fallen_id
            or (a.parent_ids is not None and fallen_id in a.parent_ids)
        ]
        if offspring:
            return max(offspring, key=lambda a: (self.score_candidate(sim, a), -a.id))

        mates = [a for a in pool if a.bond_partner_id == fallen_id]
        if mates:
            return max(mates, key=lambda a: (self.score_candidate(sim, a), -a.id))

        clanmates = [
            a for a in pool if a.lineage_id == lineage_id and a.id != fallen_id
        ]
        if clanmates:
            return max(clanmates, key=lambda a: (self.score_candidate(sim, a), -a.id))

        cast = self.cast_list(sim)
        return cast[0] if cast else None

    def toggle(self, sim: LifeSimulation) -> bool:
        self.active = not self.active
        if self.active:
            if self.protagonist_id is None or self.protagonist_id not in sim.animals:
                cast = self.cast_list(sim)
                if cast:
                    self.protagonist_id = cast[0].id
                    self._record_recent(cast[0].id)
                else:
                    self.protagonist_id = None
            self.dwell_seconds = 0.0
            self.passing_hold = 0.0
            self.last_passing_id = None
            self.last_seen_tick = sim.ticks
        return self.active

    def cycle_protagonist(self, sim: LifeSimulation) -> Animal | None:
        cast = self.cast_list(sim)
        if not cast:
            self.protagonist_id = None
            return None
        chosen = next((a for a in cast if a.id != self.protagonist_id), cast[0])
        self.protagonist_id = chosen.id
        self.dwell_seconds = 0.0
        self.passing_hold = 0.0
        self.last_passing_id = None
        self.last_seen_tick = sim.ticks
        self._record_recent(chosen.id)
        return chosen

    def _cache_protagonist(
        self,
        animal: Animal,
        sim: LifeSimulation,
        terrain: Terrain,
        elapsed: float,
    ) -> tuple[float, float, float]:
        pose = motion(sim, animal, terrain, elapsed)
        target = (pose.x, terrain.surface_height(pose.x, pose.z) + 0.9, pose.z)
        self.last_position = target
        self.last_passing_name = animal.name or f"#{animal.id}"
        self.last_passing_clan = animal.clan_name or f"Clan #{animal.lineage_id}"
        self.last_passing_lineage = animal.lineage_id
        return target

    @staticmethod
    def _framing_for(animal: Animal) -> tuple[float, float]:
        if animal.action in (Action.HUNT, Action.FLEE, Action.STALK):
            return 13.5, 0.34
        if animal.action in (
            Action.COURT,
            Action.CALL,
            Action.EAT,
            Action.EAT_CARRION,
            Action.WATER,
        ):
            return 9.5, 0.28
        return 11.8, 0.33

    @staticmethod
    def _clearance_yaw(
        target: tuple[float, float, float],
        distance: float,
        pitch: float,
        current_yaw: float,
        terrain: Terrain,
    ) -> float:
        def clearance(yaw: float) -> float:
            cx = target[0] + cos(yaw) * cos(pitch) * distance
            cy = target[1] + sin(pitch) * distance
            cz = target[2] + sin(yaw) * cos(pitch) * distance
            return cy - terrain.surface_height(cx, cz)

        base = clearance(current_yaw)
        if base >= 1.2:
            return current_yaw
        best_yaw = current_yaw
        best_clear = base
        for alt in (current_yaw + 0.55, current_yaw - 0.55):
            alt_clear = clearance(alt)
            if alt_clear > best_clear:
                best_clear = alt_clear
                best_yaw = alt
        return best_yaw

    def update(
        self,
        sim: LifeSimulation,
        terrain: Terrain,
        elapsed: float,
        dt: float,
        current_yaw: float,
    ) -> CameraGoal | None:
        if not self.active:
            return None

        banner = ""
        if self.protagonist_id is not None and self.protagonist_id not in sim.animals:
            if self.last_passing_id != self.protagonist_id:
                self.passing_hold = 3.0
                self.last_passing_id = self.protagonist_id
            if self.passing_hold > 0.0:
                self.passing_hold = max(0.0, self.passing_hold - max(0.0, dt))
                who = self.last_passing_name or f"#{self.protagonist_id}"
                clan = self.last_passing_clan or "the island"
                return CameraGoal(
                    target=self.last_position or (0.0, 4.0, 0.0),
                    distance=14.5,
                    pitch=0.38,
                    yaw=None,
                    banner=f"Remembering {who} of {clan}",
                )
            heir = self.pick_heir(
                sim, self.protagonist_id, self.last_passing_lineage
            )
            if heir is None:
                self.protagonist_id = None
                self.last_passing_id = None
                return None
            self.protagonist_id = heir.id
            self.dwell_seconds = 0.0
            self.last_passing_id = None
            self._record_recent(heir.id)
            banner = f"Heir handoff: {heir.name} of {heir.clan_name}"

        if self.protagonist_id is None:
            cast = self.cast_list(sim)
            if not cast:
                return None
            self.protagonist_id = cast[0].id
            self.dwell_seconds = 0.0
            self._record_recent(cast[0].id)

        self.dwell_seconds += max(0.0, dt)
        dramatic_events = sim.story.dramatic_since(self.last_seen_tick + 1, min_drama=4)
        self.last_seen_tick = sim.ticks

        current = sim.animals.get(self.protagonist_id)
        if current is None:
            return None

        if dramatic_events and self.dwell_seconds >= self.min_dwell * 0.55:
            for ev in reversed(dramatic_events):
                if ev.kind not in DIRECTOR_CUT_KINDS:
                    continue
                if ev.actor_id == self.protagonist_id:
                    continue
                candidate = sim.animals.get(ev.actor_id)
                if candidate is not None and not candidate.sheltered:
                    self.protagonist_id = candidate.id
                    self.dwell_seconds = 0.0
                    self._record_recent(candidate.id)
                    current = candidate
                    banner = ev.summary
                    break
        elif (
            self.dwell_seconds >= self.max_dwell
            or (current.sheltered and self.dwell_seconds >= 6.0)
        ):
            nxt = self.cycle_protagonist(sim)
            if nxt is not None:
                current = nxt
                banner = f"Following {nxt.name} of {nxt.clan_name}"

        target = self._cache_protagonist(current, sim, terrain, elapsed)
        distance, pitch = self._framing_for(current)
        chosen_yaw = self._clearance_yaw(target, distance, pitch, current_yaw, terrain)
        return CameraGoal(
            target=target,
            distance=distance,
            pitch=pitch,
            yaw=chosen_yaw,
            banner=banner,
        )
