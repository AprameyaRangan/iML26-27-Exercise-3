from pathlib import Path

import matplotlib

matplotlib.use("Agg")

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)


def cli(description: str):
    import argparse

    from .data import LOADERS

    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", choices=list(LOADERS), default="california")
    return LOADERS[p.parse_args().dataset]()
