"""Deterministic character identities, geographic landmarks, and emergent story chronicles."""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from enum import StrEnum
from math import hypot
from typing import TYPE_CHECKING

from biome_sim.weather import season_at

if TYPE_CHECKING:
    from biome_sim.habitat import Cell, Habitat
    from biome_sim.life import Animal, LifeSimulation
    from biome_sim.terrain.terrain import Terrain

_WOLF_NAMES: tuple[str, ...] = (
    "Ash", "Kael", "Fen", "Nira", "Bram", "Orla", "Tor", "Vey",
    "Riven", "Tala", "Soren", "Yara", "Hal", "Freya", "Koda", "Lyra",
    "Oren", "Maren", "Dax", "Sol", "Ulf", "Runi", "Viggo", "Astrid",
    "Cain", "Nyx", "Thorne", "Rhea", "Garrick", "Alva", "Rowan", "Cora",
)
_FOX_NAMES: tuple[str, ...] = (
    "Pip", "Runa", "Ember", "Wren", "Kit", "Fern", "Milo", "Poppy",
    "Sage", "Juniper", "Foxglove", "Briar", "Maple", "Flick", "Sunny", "Copper",
    "Reed", "Hazel", "Clover", "Ivy", "Robin", "Cedar", "Ginger", "Pippin",
    "Lark", "Amber", "Moss", "Bramble", "Sorrel", "Dusk", "Fawn", "Russet",
)
_RABBIT_NAMES: tuple[str, ...] = (
    "Clover", "Bramble", "Hazel", "Moss", "Dew", "Willow", "Thistle", "Pebble",
    "Acorn", "Meadow", "Burrow", "Finch", "Oat", "Blossom", "Pipkin", "Fern",
    "Barley", "Petal", "Sprout", "Birch", "Nettle", "Dandelion", "Flint", "Brook",
    "Mint", "Daisy", "Cinder", "Cotton", "Sage", "Sorrel", "Thyme", "Nibble",
)

_CLAN_PREFIXES: dict[str, tuple[str, ...]] = {
    "wolf": ("Frost", "Pine", "Stone", "River", "Ash", "Iron", "North", "Storm"),
    "fox": ("Red", "Briar", "Sun", "Copper", "Ember", "Fern", "Amber", "Cedar"),
    "rabbit": ("Oak", "Soft", "Clover", "Willow", "Meadow", "Dew", "Thistle", "Moss"),
}
_CLAN_SUFFIXES: dict[str, tuple[str, ...]] = {
    "wolf": ("fang", "crest", "hollow", "bend", "stride", "ridge", "watch", "pack"),
    "fox": ("brook", "hill", "meadow", "glen", "trail", "brush", "hearth", "bank"),
    "rabbit": ("warren", "moss", "field", "bank", "burrow", "vale", "down", "leaf"),
}

_PEAK_NAMES = ("Frostcrown Peak", "Northspire Ridge", "Ironcrest Peak", "Windwatch Tor")
_RIVER_NAMES = ("Silverflow River", "Clearbrook", "Cedarwater", "Mistbend Creek")
_MEADOW_NAMES = ("Greenhollow Meadow", "Sunvale Flats", "Clover Reach", "Sweetgrass Vale")
_COAST_NAMES = ("Saltwind Cliffs", "Gullshead Point", "Mistbay Shore", "Foambreach Cove")


def _mix_u32(seed: int, key: int) -> int:
    x = ((seed & 0xFFFFFFFF) ^ ((key * 0x9E3779B1) & 0xFFFFFFFF)) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x85EBCA6B) & 0xFFFFFFFF
    x ^= x >> 13
    return x


def character_name(seed: int, animal_id: int, species: str) -> str:
    pool = (
        _WOLF_NAMES
        if species == "wolf"
        else _FOX_NAMES
        if species == "fox"
        else _RABBIT_NAMES
    )
    h = _mix_u32(seed, animal_id)
    base = pool[h % len(pool)]
    return f"{base}"


def clan_name(seed: int, lineage_id: int, species: str) -> str:
    sp = species if species in _CLAN_PREFIXES else "rabbit"
    prefixes = _CLAN_PREFIXES[sp]
    suffixes = _CLAN_SUFFIXES[sp]
    h = _mix_u32(seed ^ 0x517CC1B7, max(1, lineage_id))
    pre = prefixes[h % len(prefixes)]
    s_idx = (h >> 8) % len(suffixes)
    if suffixes[s_idx].lower() == pre.lower():
        s_idx = (s_idx + 1) % len(suffixes)
    return f"{pre}{suffixes[s_idx]}"


class EventKind(StrEnum):
    BIRTH = "birth"
    FIRST_HUNT = "first_hunt"
    APEX_HUNT = "apex_hunt"
    PACK_HUNT = "pack_hunt"
    CLOSE_ESCAPE = "close_escape"
    MATE_BOND = "mate_bond"
    TERRITORY_CLASH = "territory_clash"
    STRAIT_CROSSING = "strait_crossing"
    WILDFIRE_FLIGHT = "wildfire_flight"
    ELDER_MILESTONE = "elder_milestone"
    PASSING = "passing"


@dataclass(frozen=True, slots=True)
class Landmark:
    name: str
    kind: str
    x: float
    z: float
    elevation: float


@dataclass(frozen=True, slots=True)
class LandmarkMap:
    landmarks: tuple[Landmark, ...] = ()

    @classmethod
    def from_world(
        cls,
        terrain: Terrain | None,
        habitat: Habitat,
        seed: int,
    ) -> LandmarkMap:
        if terrain is None or not habitat.land:
            return cls(())
        found: list[Landmark] = []
        # 1. Peak landmark
        peak_cell = max(habitat.land, key=lambda c: habitat.land[c].elevation)
        pk_el = habitat.land[peak_cell].elevation
        px, pz = habitat.position(peak_cell)
        h_pk = _mix_u32(seed, 101)
        found.append(
            Landmark(
                _PEAK_NAMES[h_pk % len(_PEAK_NAMES)],
                "peak" if pk_el >= 12.0 else "ridge",
                px,
                pz,
                pk_el,
            )
        )

        # 2. Main river landmark
        if habitat.freshwater:
            fw = sorted(habitat.freshwater)
            mid_cell = fw[len(fw) // 2]
            rx, rz = habitat.position(mid_cell)
            h_rv = _mix_u32(seed, 202)
            found.append(
                Landmark(
                    _RIVER_NAMES[h_rv % len(_RIVER_NAMES)],
                    "river",
                    rx,
                    rz,
                    habitat.land[mid_cell].elevation,
                )
            )

        # 3. Fertile valley / meadow centroid
        fertile = [c for c, g in habitat.land.items() if g.fertile]
        if fertile:
            cx_m = sum(habitat.position(c)[0] for c in fertile) / len(fertile)
            cz_m = sum(habitat.position(c)[1] for c in fertile) / len(fertile)
            h_md = _mix_u32(seed, 303)
            found.append(
                Landmark(
                    _MEADOW_NAMES[h_md % len(_MEADOW_NAMES)],
                    "meadow",
                    cx_m,
                    cz_m,
                    max(0.0, terrain.surface_height(cx_m, cz_m)),
                )
            )

        # 4. Coastal cliffs / shore
        coast = [
            c
            for c, g in habitat.land.items()
            if habitat.island_of(c) == 0 and g.elevation < 6.0 and len(g.neighbors) < 8
        ]
        if coast:
            shore_cell = max(
                coast,
                key=lambda c: (
                    habitat.land[c].slope,
                    -hypot(habitat.position(c)[0], habitat.position(c)[1]),
                ),
            )
            sx, sz = habitat.position(shore_cell)
            h_cs = _mix_u32(seed, 404)
            found.append(
                Landmark(
                    _COAST_NAMES[h_cs % len(_COAST_NAMES)],
                    "coast",
                    sx,
                    sz,
                    habitat.land[shore_cell].elevation,
                )
            )

        # 5. Satellite islands
        islands: dict[int, list[Cell]] = {}
        for cell in habitat.land:
            isl = habitat.island_of(cell)
            if isl > 0:
                islands.setdefault(isl, []).append(cell)
        for isl, cells in sorted(islands.items()):
            ix = sum(habitat.position(c)[0] for c in cells) / len(cells)
            iz = sum(habitat.position(c)[1] for c in cells) / len(cells)
            found.append(
                Landmark(
                    f"Outer Isle {isl + 1}",
                    "island",
                    ix,
                    iz,
                    max(0.0, terrain.surface_height(ix, iz)),
                )
            )
        return cls(tuple(found))

    def describe(self, x: float, z: float, island_id: int = 0) -> str:
        if island_id > 0:
            return f"on Outer Isle {island_id + 1}"
        if not self.landmarks:
            return "on the island"
        nearest = min(
            self.landmarks,
            key=lambda lm: hypot(lm.x - x, lm.z - z),
        )
        if nearest.kind == "peak":
            return f"below {nearest.name}"
        if nearest.kind in ("river", "coast"):
            return f"near {nearest.name}"
        if nearest.kind == "meadow":
            return f"in {nearest.name}"
        return f"on {nearest.name}"


@dataclass(frozen=True, slots=True)
class StoryEvent:
    tick: int
    time: float
    season: str
    kind: EventKind
    drama: int
    actor_id: int
    actor_name: str
    clan_name: str
    species: str
    location: str
    summary: str
    partner_id: int | None = None
    cell: tuple[int, int] = (0, 0)

    def to_dict(self) -> dict[str, object]:
        return {
            "tick": self.tick,
            "time": round(self.time, 2),
            "season": self.season,
            "kind": self.kind.value,
            "drama": self.drama,
            "actor_id": self.actor_id,
            "actor_name": self.actor_name,
            "clan_name": self.clan_name,
            "species": self.species,
            "location": self.location,
            "summary": self.summary,
            "partner_id": self.partner_id,
        }


class StoryLog:
    def __init__(self, maxlen: int = 1200) -> None:
        self.events: deque[StoryEvent] = deque(maxlen=maxlen)

    def record(self, event: StoryEvent) -> None:
        self.events.append(event)

    def recent(self, n: int = 8) -> list[StoryEvent]:
        if n <= 0:
            return []
        return list(self.events)[-n:]

    def for_actor(self, actor_id: int) -> list[StoryEvent]:
        return [e for e in self.events if e.actor_id == actor_id or e.partner_id == actor_id]

    def for_clan(self, clan: str) -> list[StoryEvent]:
        return [e for e in self.events if e.clan_name == clan]

    def dramatic_since(self, tick: int, min_drama: int = 3) -> list[StoryEvent]:
        return [e for e in self.events if e.tick >= tick and e.drama >= min_drama]


def _pick_protagonist(sim: LifeSimulation) -> tuple[dict[str, object] | None, Animal | None]:
    living: Animal | None = None
    if sim.animals:
        living = max(
            sim.animals.values(),
            key=lambda a: (
                a.biography.score(),
                len(sim.story.for_actor(a.id)),
                a.generation,
                a.age,
            ),
        )
    living_score = (
        living.biography.score() + len(sim.story.for_actor(living.id))
        if living is not None
        else -1
    )
    best_hist: dict[str, object] | None = sim.notable_history[0] if sim.notable_history else None
    hist_score = (
        int(best_hist["score"]) + len(sim.story.for_actor(int(best_hist["id"])))
        if best_hist is not None
        else -1
    )
    if living is not None and living_score >= hist_score:
        return None, living
    if best_hist is not None:
        return best_hist, None
    return None, living


def format_story_saga(sim: LifeSimulation, seed: int) -> str:
    hist, living = _pick_protagonist(sim)
    season = season_at(sim.time)
    lines = [
        f"Island Story · Seed {seed & 0xFFFFFFFF} · {sim.time:.1f}s ({season})",
        "",
    ]
    if living is not None:
        pid = living.id
        pname = living.name or character_name(seed, pid, living.species.value)
        pclan = living.clan_name or clan_name(seed, living.lineage_id, living.species.value)
        pspecies = living.species.value
        pvar = living.variant_name
        pgen = living.generation
        porigin = living.biography.origin_island + 1
        poffspring = living.biography.offspring
        status = f"living ({living.age:.0f}s old)"
    elif hist is not None:
        pid = int(hist["id"])
        pname = str(hist.get("name") or character_name(seed, pid, str(hist["species"])))
        pclan = str(hist.get("clan_name") or f"#{pid}")
        pspecies = str(hist["species"])
        pvar = str(hist["variant"])
        pgen = int(hist["generation"])
        porigin = int(hist["origin_island"]) + 1
        poffspring = int(hist["offspring"])
        status = f"deceased ({hist.get('cause_of_death', 'unknown')} at {hist['age']}s)"
    else:
        lines.append("No notable protagonists recorded yet.")
        return "\n".join(lines)

    lines.append(
        f"Protagonist: {pname} of the {pclan} clan "
        f"(#{pid} {pvar} {pspecies}, generation {pgen}, born on Island {porigin}, {status})."
    )
    actor_events = sim.story.for_actor(pid)
    if actor_events:
        lines.append("")
        lines.append("Chronicle:")
        for ev in actor_events:
            lines.append(f"  - [{int(ev.time):4d}s · {ev.season}] {ev.summary}")
    lines.append("")
    lines.append(f"Family Legacy: raised {poffspring} offspring.")

    # Top active highlights across the whole island
    highlights = sorted(sim.story.events, key=lambda e: (-e.drama, -e.tick))[:5]
    if highlights:
        lines.append("")
        lines.append("Recent Island Headlines:")
        for ev in highlights:
            lines.append(f"  * [{int(ev.time):4d}s] {ev.summary} ({ev.location})")

    if sim.landmarks.landmarks:
        lm_str = ", ".join(f"{lm.name} ({lm.kind})" for lm in sim.landmarks.landmarks[:5])
        lines.append("")
        lines.append(f"Landmarks: {lm_str}")
    return "\n".join(lines)


def format_family_tree(sim: LifeSimulation, seed: int) -> str:
    season = season_at(sim.time)
    if not sim.animals:
        return (
            f"Clan Family Tree · Seed {seed & 0xFFFFFFFF} · {sim.time:.1f}s ({season})\n"
            "\nNo living wildlife clans on the island."
        )

    by_clan: dict[int, list[Animal]] = defaultdict(list)
    for animal in sim.animals.values():
        by_clan[animal.lineage_id].append(animal)

    cid, members = max(
        by_clan.items(),
        key=lambda item: (
            len(item[1]),
            max(a.generation for a in item[1]),
            sim.clan_births.get(item[0], 0),
            -item[0],
        ),
    )
    members_by_id = {a.id: a for a in members}
    sample = members[0]
    species_val = sample.species.value
    cname = sample.clan_name or clan_name(seed, cid, species_val)

    children: dict[int, list[Animal]] = defaultdict(list)
    roots: list[Animal] = []
    for a in sorted(members, key=lambda item: (item.generation, item.id)):
        if a.mother_id is not None and a.mother_id in members_by_id:
            children[a.mother_id].append(a)
        else:
            roots.append(a)

    lines = [
        f"Clan Family Tree · {cname} (Clan #{cid}, {species_val}) · Seed {seed & 0xFFFFFFFF} · {sim.time:.1f}s ({season})",
        "",
    ]

    emitted = 0
    max_entries = 24

    def _visit(node: Animal, depth: int) -> None:
        nonlocal emitted
        if emitted >= max_entries:
            return
        emitted += 1
        indent = "  " * depth + ("|- " if depth > 0 else "")
        stage = (
            "Elder"
            if node.age >= node.lifespan * 0.68
            else ("Adult" if node.adult else "Juvenile")
        )
        nname = node.name or character_name(seed, node.id, node.species.value)
        extras: list[str] = []
        if node.bond_partner_id is not None and node.bond_partner_id in sim.animals:
            mate = sim.animals[node.bond_partner_id]
            extras.append(f"mate {mate.name or f'#{mate.id}'}")
        bio = node.biography
        bio_parts = []
        if bio.hunts:
            bio_parts.append(f"{bio.hunts}h")
        if bio.offspring:
            bio_parts.append(f"{bio.offspring}y")
        if bio.crossings:
            bio_parts.append(f"{bio.crossings}x")
        if bio_parts:
            extras.append("/".join(bio_parts))
        extra_str = f" [{', '.join(extras)}]" if extras else ""
        lines.append(
            f"{indent}{nname} #{node.id} · Gen {node.generation} · {node.variant_name} · {stage}{extra_str}"
        )
        for child in children.get(node.id, ()):
            _visit(child, depth + 1)

    for root in roots:
        if emitted >= max_entries:
            break
        _visit(root, 0)

    if len(members) > emitted:
        lines.append(f"  ... (+{len(members) - emitted} more living clan members)")
    islands = len(sim.clan_islands.get(cid, ())) or 1
    total_births = sim.clan_births.get(cid, 0)
    lines.append("")
    lines.append(
        f"Summary: {len(members)} living · {total_births} total clan births · {islands} {'island' if islands == 1 else 'islands'} settled"
    )
    return "\n".join(lines)


def format_markdown_chronicle(sim: LifeSimulation, seed: int) -> str:
    season = season_at(sim.time)
    pop = Counter(a.species.value for a in sim.animals.values())
    ripe_carrots = sum(1 for p in sim.plants.values() if p.stage.value == "ripe")
    hawks = len(sim.hawks.hawks) if sim.hawks is not None else 0
    bees = len(sim.pollination.workers)
    frogs = sim.wetlands.living
    fish = sum(len(s.fish) for s in sim.aquatic.schools) if sim.aquatic is not None else 0
    birds = sum(len(c.birds) for c in sim.coastal.colonies) if sim.coastal is not None else 0
    migs = sim.coastal.migrations if sim.coastal is not None else 0
    total_births = sum(sim.stats.births.values())
    total_deaths = sum(sim.stats.deaths.values())
    max_gen = max((a.generation for a in sim.animals.values()), default=1)
    active_clans = len({a.lineage_id for a in sim.animals.values()})

    lines = [
        f"# Island Chronicle · Seed {seed & 0xFFFFFFFF} ({sim.time:.1f}s · {season})",
        "",
        "## Ecological Snapshot",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Rabbits / Foxes / Wolves | {pop['rabbit']} / {pop['fox']} / {pop['wolf']} |",
        f"| Hawks / Bees / Frogs | {hawks} / {bees} / {frogs} |",
        f"| Coastal Fish / Birds (Migrations) | {fish} / {birds} ({migs}) |",
        f"| Ripe Carrots / Berries | {ripe_carrots} / {sim.berries.total_ripe} |",
        f"| Births / Deaths / Crossings | {total_births} / {total_deaths} / {sim.stats.island_crossings} |",
        f"| Active Clans / Max Generation | {active_clans} / {max_gen} |",
        "",
        "## Named Landmarks",
        "",
    ]
    if sim.landmarks.landmarks:
        lines.extend(
            [
                "| Landmark | Feature | Coordinates |",
                "| --- | --- | --- |",
            ]
        )
        for lm in sim.landmarks.landmarks:
            lines.append(f"| {lm.name} | {lm.kind} | ({lm.x:.1f}, {lm.z:.1f}) |")
    else:
        lines.append("No named topographic landmarks recorded.")

    lines.extend(
        [
            "",
            "## Protagonist Saga",
            "",
            "```text",
            format_story_saga(sim, seed),
            "```",
            "",
            "## Dominant Clan Lineage",
            "",
            "```text",
            format_family_tree(sim, seed),
            "```",
            "",
            "## Top Dramatic Moments",
            "",
        ]
    )
    highlights = sorted(sim.story.events, key=lambda e: (-e.drama, -e.tick))[:12]
    if highlights:
        for ev in highlights:
            lines.append(
                f"- **[{int(ev.time)}s · {ev.season}]** {ev.summary} *({ev.location})*"
            )
    else:
        lines.append("- No dramatic story events recorded yet.")
    lines.append("")
    return "\n".join(lines)
