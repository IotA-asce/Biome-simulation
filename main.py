import argparse
import json

from biome_sim.audit import compare, comparison_table, parse_seeds
from biome_sim.replay import advance_to, build_world, random_seed, report, ticks_at
from biome_sim.scenario import Scenario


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
        "--scenario",
        type=Scenario,
        choices=list(Scenario),
        default=Scenario.NATURAL,
        help="Choose a controlled starting condition.",
    )
    args = parser.parse_args(argv)
    if args.compare is not None:
        result = compare(
            args.compare,
            args.at if args.at is not None else ticks_at("600"),
            args.scenario,
        )
        print(json.dumps(result, indent=2) if args.report else comparison_table(result))
        return
    target = args.at or 0
    if args.report:
        seed = args.seed if args.seed is not None else random_seed()
        _, life = build_world(seed, args.scenario)
        advance_to(life, target)
        print(json.dumps(report(life, seed), indent=2))
        return

    from biome_sim.app import run

    run(args.seed, initial_tick=target, scenario=args.scenario)


if __name__ == "__main__":
    main()
