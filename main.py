import argparse
import json
from pathlib import Path

from biome_sim.audit import compare, comparison_table, parse_seeds
from biome_sim.bookmarks import load
from biome_sim.replay import advance_to, build_world, format_chronicle, random_seed, report, ticks_at
from biome_sim.scenario import Scenario
from biome_sim.story import (
    format_family_tree,
    format_markdown_chronicle,
    format_story_saga,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explore a seeded island ecosystem.")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument(
        "--seed", type=int, help="World seed to replay (defaults to a new seed)."
    )
    seeds.add_argument(
        "--compare",
        metavar="SEED,SEED,...",
        type=parse_seeds,
        help="Compare several seeds without opening a window.",
    )
    seeds.add_argument(
        "--open-replay", metavar="FILE", type=Path, help="Open a saved replay bookmark."
    )
    parser.add_argument(
        "--at",
        metavar="SECONDS",
        type=ticks_at,
        default=None,
        help="Start at the specified simulated time, rounded down to a fixed tick.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print a JSON report at that time without opening a window.",
    )
    parser.add_argument(
        "--chronicle",
        action="store_true",
        help="Print a human-readable island chronicle at that time without opening a window.",
    )
    parser.add_argument(
        "--story",
        action="store_true",
        help="Print a protagonist-centered character story saga without opening a window.",
    )
    parser.add_argument(
        "--family",
        action="store_true",
        help="Print the dominant clan family tree without opening a window.",
    )
    parser.add_argument(
        "--export-chronicle",
        metavar="FILE",
        type=Path,
        default=None,
        help="Write a Markdown island chronicle report to FILE without opening a window.",
    )
    parser.add_argument(
        "--scenario",
        type=Scenario,
        choices=list(Scenario),
        default=None,
        help="Choose a controlled starting condition.",
    )
    args = parser.parse_args(argv)
    scenario = args.scenario or Scenario.NATURAL
    view = None
    seed = args.seed
    target = args.at if args.at is not None else (ticks_at("1800") if (args.chronicle or args.story or args.family or args.export_chronicle is not None) else 0)
    if args.open_replay is not None:
        if args.at is not None or args.scenario is not None:
            parser.error("--open-replay already supplies a time and scenario")
        try:
            bookmark = load(args.open_replay)
        except (OSError, ValueError, OverflowError) as error:
            parser.error(f"could not open replay: {error}")
        seed, target, scenario, view = (
            bookmark.seed,
            bookmark.tick,
            bookmark.scenario,
            bookmark.view,
        )
    if args.compare is not None:
        result = compare(
            args.compare,
            args.at if args.at is not None else ticks_at("600"),
            scenario,
        )
        print(json.dumps(result, indent=2) if args.report else comparison_table(result))
        return
    if args.report or args.chronicle or args.story or args.family or args.export_chronicle is not None:
        seed = seed if seed is not None else random_seed()
        _, life = build_world(seed, scenario)
        advance_to(life, target)
        if args.export_chronicle is not None:
            args.export_chronicle.parent.mkdir(parents=True, exist_ok=True)
            args.export_chronicle.write_text(
                format_markdown_chronicle(life, seed), encoding="utf-8"
            )
            print(f"Exported chronicle to {args.export_chronicle}")
        elif args.family:
            print(format_family_tree(life, seed))
        elif args.story:
            print(format_story_saga(life, seed))
        elif args.report:
            print(json.dumps(report(life, seed), indent=2))
        else:
            print(format_chronicle(report(life, seed)))
        return

    from biome_sim.app import run

    run(seed, initial_tick=target, scenario=scenario, initial_view=view)


if __name__ == "__main__":
    main()
