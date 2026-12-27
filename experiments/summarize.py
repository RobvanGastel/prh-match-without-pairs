"""Print the mean over seeds, with the lowest and highest seed, for every experiment."""

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main(output: Path):
    for folder in sorted(p for p in output.iterdir() if p.is_dir()):
        values = defaultdict(list)
        for path in sorted(folder.glob("*.json")):
            name = path.stem.rsplit("_", 1)[0]
            for key, value in json.loads(path.read_text())["results"].items():
                values[name, key].append(value)

        print(f"\n## {folder.name}\n\n| Run | Result | Seeds | Mean | Range |")
        print("|---|---|---:|---:|---:|")
        for (name, key), v in values.items():
            digits = 3 if max(v) <= 1 and isinstance(v[0], float) else 1
            mean, low, high = (f"{z:.{digits}f}" for z in (sum(v) / len(v), min(v), max(v)))
            print(f"| {name} | {key} | {len(v)} | {mean} | {low} to {high} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default="output", help="Folder with the results")
    main(parser.parse_args().output)
