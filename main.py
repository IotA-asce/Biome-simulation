import argparse

from biome_sim.app import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Explore a seeded island ecosystem.")
    parser.add_argument(
        "--seed", type=int, help="World seed to replay (defaults to a new seed)."
    )
    run(parser.parse_args().seed)
