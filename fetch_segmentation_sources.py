"""Fetch the three pinned segmentation author checkouts."""

import argparse
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
MODELS = ("sam2", "efficienttam", "edgetam")


def git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author-root", type=Path, default=ROOT / "authors")
    args = parser.parse_args()
    args.author_root.mkdir(parents=True, exist_ok=True)
    upstreams = json.loads((ROOT / "upstreams.json").read_text())
    for name in MODELS:
        url, revision = upstreams[name]
        dest = args.author_root / name
        dest.mkdir(exist_ok=True)
        if not any(dest.iterdir()):
            git(dest, "init", "-q")
            git(dest, "remote", "add", "origin", url)
            git(dest, "fetch", "-q", "--depth=1", "origin", revision)
            git(dest, "checkout", "-q", "--detach", "FETCH_HEAD")
        if not (dest / ".git").exists() or git(dest, "rev-parse", "HEAD") != revision:
            raise SystemExit(f"{dest} differs from the pinned revision {revision}.")
        print(f"Verified {name} @ {revision}")


if __name__ == "__main__":
    main()
