import argparse
import json

from biome_sim.replay import advance_to, build_world, random_seed, report, ticks_at


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explore a seeded island ecosystem.")
    parser.add_argument(
        "--seed", type=int, help="World seed to replay (defaults to a new seed)."
    )
    parser.add_argument(
        "--at",
        metavar="SECONDS",
        type=ticks_at,
        default=0,
        help="Start at the specified simulated time, rounded down to a fixed tick.",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Print a JSON report at that time without opening a window.",
    )
    args = parser.parse_args(argv)
    if args.report:
        seed = args.seed if args.seed is not None else random_seed()
        _, life = build_world(seed)
        advance_to(life, args.at)
        print(json.dumps(report(life, seed), indent=2))
        return

    from biome_sim.app import run

    run(args.seed, initial_tick=args.at)


if __name__ == "__main__":
    main()
