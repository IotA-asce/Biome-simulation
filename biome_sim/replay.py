"""Run a seeded world to a fixed tick and report its current state."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from math import isfinite
from time import time_ns

from biome_sim.core.prng import Mulberry32
from biome_sim.habitat import Habitat
from biome_sim.life import STEP, CarrotStage, Death, LifeSimulation, Sex, Species
from biome_sim.pollination import Bloom
from biome_sim.scenario import Scenario
from biome_sim.story import character_name, clan_name
from biome_sim.terrain.terrain import Terrain, TerrainParams
from biome_sim.weather import season_at


def random_seed() -> int:
    return Mulberry32(time_ns()).random_u32()


def ticks_at(seconds: str) -> int:
    ticks = float(seconds) / STEP
    if not isfinite(ticks) or ticks < 0:
        raise ValueError("use finite, nonnegative simulated seconds")
    return int(ticks)


def build_world(
    seed: int, scenario: Scenario = Scenario.NATURAL
) -> tuple[Terrain, LifeSimulation]:
    terrain = Terrain(TerrainParams(seed=seed & 0xFFFFFFFF))
    return terrain, LifeSimulation(
        Habitat.from_terrain(terrain),
        terrain.params.seed,
        terrain=terrain,
        scenario=scenario,
    )


def advance_to(
    sim: LifeSimulation, tick: int, keep_going: Callable[[], bool] | None = None
) -> bool:
    if tick < sim.ticks:
        raise ValueError("the target tick is earlier than the current state")
    while sim.ticks < tick:
        if keep_going is not None and not keep_going():
            return False
        end = min(tick, sim.ticks + 128)
        for _ in range(sim.ticks, end):
            sim.step()
    return True


def report(sim: LifeSimulation, seed: int) -> dict[str, object]:
    animals = Counter((a.species, a.sex) for a in sim.animals.values())
    carrots = Counter(p.stage for p in sim.plants.values())
    flowers = Counter(p.stage for p in sim.pollination.flowers.values())
    aquatic = sim.aquatic
    coastal = sim.coastal
    return {
        "schema_version": 1,
        "seed": seed & 0xFFFFFFFF,
        "scenario": sim.scenario,
        "tick": sim.ticks,
        "simulation_seconds": sim.time,
        "animals": {
            species.value: {
                "living": sum(animals[species, sex] for sex in Sex),
                "male": animals[species, Sex.MALE],
                "female": animals[species, Sex.FEMALE],
                "births": sim.stats.births[species],
                "deaths": {
                    cause.value: sim.stats.deaths[species, cause] for cause in Death
                },
            }
            for species in Species
        },
        "carrots": {
            **{stage.value: carrots[stage] for stage in CarrotStage},
            "eaten": sim.stats.carrots_eaten,
            "rotted": sim.stats.carrots_rotted,
        },
        "shelters": {
            "burrow_visits": sim.stats.burrow_visits,
            "den_litters": sim.stats.den_litters,
            "burrow_litters": sim.stats.burrow_litters,
        },
        "carrion": {
            "available": sum(
                len(portions) for portions in sim.carrion.remains.values()
            ),
            "scavenged": sim.carrion.scavenged,
            "decomposed": sim.carrion.decomposed,
            "fish_washed_up": sim.carrion.fish_arrivals,
            "fish_scavenged": sim.carrion.fish_scavenged,
            "enriched_carrot_patches": len(sim.carrion.fertility),
        },
        "rabbit_alarms": {
            "thumps": sim.stats.thumps,
            "heard": sim.stats.warnings_heard,
        },
        "drinks": sim.stats.drinks,
        "rain_pools": {
            "basins": len(sim.pools.basins),
            "drinkable": len(sim.pools.active),
            "drinks": sim.pools.drinks,
            "fill": [round(basin.fill, 4) for basin in sim.pools.basins.values()],
        },
        "wetlands": {
            "frogs": sim.wetlands.living,
            "tadpoles": sim.wetlands.tadpoles,
            "clutches": sim.wetlands.spawns,
            "hatched": sim.wetlands.hatched,
            "metamorphosed": sim.wetlands.metamorphosed,
            "migrations": sim.wetlands.arrivals,
            "brood_lost_to_drought": sim.wetlands.dried,
            "insect_meals": sim.wetlands.meals,
            "deaths": sim.wetlands.deaths,
        },
        "weather": {
            "condition": sim.weather.condition,
            "season": season_at(sim.time),
            "soil_moisture_delta": sim.weather.moisture_delta,
        },
        "aquatic": {
            "schools": len(aquatic.schools) if aquatic else 0,
            "fish": sum(len(school.fish) for school in aquatic.schools)
            if aquatic
            else 0,
            "births": aquatic.births if aquatic else 0,
            "deaths": aquatic.deaths if aquatic else 0,
            "algae_meals": aquatic.meals if aquatic else 0,
            "caught_by_birds": aquatic.caught if aquatic else 0,
        },
        "coastal_birds": {
            "living": sum(len(colony.birds) for colony in coastal.colonies)
            if coastal
            else 0,
            "colonies": len(coastal.colonies) if coastal else 0,
            "hatches": coastal.hatches if coastal else 0,
            "deaths": coastal.deaths if coastal else 0,
            "fish_caught": coastal.catches if coastal else 0,
            "nest_deliveries": coastal.deliveries if coastal else 0,
        },
        "pollination": {
            "flowers_open": flowers[Bloom.OPEN],
            "flower_patches": len(sim.pollination.flowers),
            "workers": len(sim.pollination.workers),
            "hives": len(sim.pollination.hives),
            "transfers": sim.pollination.transfers,
            "hatches": sim.pollination.hatches,
        },
        "berries": {
            "bushes": len(sim.berries.bushes),
            "ripe": sim.berries.total_ripe,
            "eaten": sim.berries.eaten,
        },
        "wildfire": {
            "active_burning": len(sim.wildfire.burning),
            "fertile_ash": len(sim.wildfire.ash),
            "ignitions": sim.wildfire.ignitions,
            "cells_burned": sim.wildfire.cells_burned,
        },
        "salmon": {
            "active": len(sim.salmon.fish),
            "spawns": sim.salmon.spawns,
            "caught": sim.salmon.caught,
        },
        "raptors": {
            "hawks": len(sim.hawks.hawks) if sim.hawks else 0,
            "rabbits_caught": sim.hawks.catches if sim.hawks else 0,
            "frogs_caught": sim.hawks.frog_catches if sim.hawks else 0,
            "stoops": sim.hawks.stoops if sim.hawks else 0,
        },
        "genetics": {
            species.value: _trait_summary(
                [a for a in sim.animals.values() if a.species == species]
            )
            for species in Species
        },
        "archipelago": {
            "islands": len(set(sim.habitat.island_ids.values())) or 1,
            "strait_links": len(sim.habitat.strait_links),
            "crossings": sim.stats.island_crossings,
            "per_island_rabbits": {
                str(isl): _trait_summary(
                    [
                        a
                        for a in sim.animals.values()
                        if a.species == Species.RABBIT
                        and sim.habitat.island_of(a.cell) == isl
                    ]
                )
                for isl in sorted(set(sim.habitat.island_ids.values()) or {0})
            },
        },
        "notable_lineages": _notable_lineages(sim),
        "clans": _top_clans(sim),
        "landmarks": [
            {
                "name": lm.name,
                "kind": lm.kind,
                "x": round(lm.x, 1),
                "z": round(lm.z, 1),
                "elevation": round(lm.elevation, 1),
            }
            for lm in sim.landmarks.landmarks
        ],
        "story_events": [ev.to_dict() for ev in sim.story.recent(16)],
    }


def _top_clans(sim: LifeSimulation) -> list[dict[str, object]]:
    living_members: dict[int, list] = {}
    for animal in sim.animals.values():
        living_members.setdefault(animal.lineage_id, []).append(animal)
    all_clans = set(living_members) | set(sim.clan_births)
    summaries = []
    for cid in all_clans:
        members = living_members.get(cid, [])
        species = sim.clan_species.get(cid)
        sp_val = species.value if species is not None else "unknown"
        cname = members[0].clan_name if members and members[0].clan_name else clan_name(sim.seed, cid, sp_val)
        summaries.append(
            {
                "lineage_id": cid,
                "clan_name": cname,
                "species": sp_val,
                "living": len(members),
                "births": sim.clan_births.get(cid, 0),
                "islands": sorted(sim.clan_islands.get(cid, ())),
                "variants": dict(Counter(a.variant_name for a in members)),
            }
        )
    summaries.sort(key=lambda item: (-int(item["living"]), -int(item["births"]), int(item["lineage_id"])))
    return summaries[:8]


def _notable_lineages(sim: LifeSimulation) -> list[dict[str, object]]:
    living = [
        {
            "id": a.id,
            "name": a.name or character_name(sim.seed, a.id, a.species.value),
            "clan_name": a.clan_name or clan_name(sim.seed, a.lineage_id, a.species.value),
            "species": a.species.value,
            "variant": a.variant_name,
            "generation": a.generation,
            "age": round(a.age, 1),
            "status": "living",
            "score": a.biography.score(),
            "origin_island": a.biography.origin_island,
            "crossings": a.biography.crossings,
            "escapes": a.biography.escapes,
            "hunts": a.biography.hunts,
            "offspring": a.biography.offspring,
            "milestones": list(a.biography.milestones),
        }
        for a in sim.animals.values()
        if a.biography.score() >= 3
    ]
    combined = living + list(sim.notable_history)
    combined.sort(key=lambda item: (-int(item["score"]), int(item["id"])))
    return combined[:6]


def _trait_summary(members: list) -> dict[str, object]:
    if not members:
        return {"count": 0, "max_generation": 0, "variants": {}}
    n = len(members)
    return {
        "count": n,
        "max_generation": max(a.generation for a in members),
        "mean_speed": round(sum(a.traits.speed for a in members) / n, 4),
        "mean_size": round(sum(a.traits.size for a in members) / n, 4),
        "mean_vision": round(sum(a.traits.vision for a in members) / n, 4),
        "mean_coat": round(sum(a.traits.coat for a in members) / n, 4),
        "variants": dict(Counter(a.variant_name for a in members)),
    }


def format_chronicle(data: dict[str, object]) -> str:
    weather = data["weather"]
    animals = data["animals"]
    raptors = data["raptors"]
    coastal = data["coastal_birds"]
    aquatic = data["aquatic"]
    berries = data["berries"]
    wetlands = data["wetlands"]
    arch = data["archipelago"]
    genetics = data["genetics"]
    lineages = data["notable_lineages"]

    lines = [
        f"Island Chronicle · Seed {data['seed']} · {data['simulation_seconds']:.1f}s · {data['scenario']} · {weather['season']}",
        (
            "Populations: "
            f"rabbits={animals['rabbit']['living']} "
            f"foxes={animals['fox']['living']} "
            f"wolves={animals['wolf']['living']} "
            f"hawks={raptors['hawks']} "
            f"birds={coastal['living']} "
            f"fish={aquatic['fish']} "
            f"frogs={wetlands['frogs']} "
            f"berries_ripe={berries['ripe']}"
        ),
        (
            f"Archipelago: islands={arch['islands']}, "
            f"strait_links={arch['strait_links']}, "
            f"crossings={arch['crossings']}"
        ),
    ]
    for isl, summary in arch["per_island_rabbits"].items():
        if summary["count"] > 0:
            lines.append(
                f"  Island {isl} rabbits: count={summary['count']} "
                f"coat={summary['mean_coat']} speed={summary['mean_speed']} size={summary['mean_size']}"
            )
    lines.append("Genetics:")
    for sp, summary in genetics.items():
        if summary["count"] > 0:
            lines.append(
                f"  {sp}: count={summary['count']} max_gen={summary['max_generation']} "
                f"coat={summary['mean_coat']} speed={summary['mean_speed']} size={summary['mean_size']} "
                f"variants={summary['variants']}"
            )
    lines.append("Notable Lineages:")
    if not lineages:
        lines.append("  None recorded yet.")
    else:
        for item in lineages:
            status = item.get("status") or f"deceased: {item.get('cause_of_death', 'unknown')}"
            lines.append(
                f"  {item.get('name', '')} ({item.get('clan_name', '')}) "
                f"#{item['id']} {item['species']} [{item['variant']}] gen {item['generation']}, "
                f"age {item['age']}s ({status}), score {item['score']} "
                f"[crossings={item['crossings']}, escapes={item['escapes']}, hunts={item['hunts']}, offspring={item['offspring']}]"
            )
            if item["milestones"]:
                lines.append("    Milestones: " + "; ".join(item["milestones"]))
    clans = data.get("clans", ())
    lines.append("Top Clans:")
    if not clans:
        lines.append("  None active.")
    else:
        for clan in clans[:5]:
            cname = clan.get("clan_name") or f"Clan #{clan['lineage_id']}"
            lines.append(
                f"  {cname} (Clan #{clan['lineage_id']}, {clan['species']}): "
                f"living={clan['living']}, births={clan['births']}, "
                f"islands={clan['islands']}, variants={clan['variants']}"
            )
    return "\n".join(lines)
