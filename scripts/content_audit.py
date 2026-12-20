"""Hash original files, including unused candidates. Writes only a new manifest."""
import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from collections import Counter


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def hash_one(item):
    root, rel = item
    data = (root / rel).read_bytes()
    return rel, hashlib.sha256(data).hexdigest(), len(data)


def audit(root, dest):
    files = {}
    for split in ["train", "val", "test", "mfm_train"]:
        for row in rows(root / f"data/csv/{split}.csv"):
            files[row["path"]] = True
    for manifest in sorted((root / "data/raw_v2/_manifests").glob("*.csv")):
        for row in rows(manifest):
            files[row["path"]] = True
    for split in ["v2_all", "v2_mfm_train", "realworld_all"]:
        for row in rows(root / f"data/csv/{split}.csv"):
            files[row["path"]] = True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    paths = sorted(files)
    with tmp.open("w", encoding="utf-8", newline="") as f, ThreadPoolExecutor(5) as pool:
        wr = csv.writer(f)
        wr.writerow(["path", "sha256", "bytes"])
        for start in range(0, len(paths), 4000):
            wr.writerows(pool.map(hash_one, ((root, p) for p in paths[start:start+4000])))
            if start % 40000 == 0:
                print(start, "/", len(paths), flush=True)
    tmp.replace(dest)
    print("Files verified", len(paths))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--out", type=Path, default=Path("verified/hashes.csv"))
    args = p.parse_args()
    audit(args.root, args.out)
