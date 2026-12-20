"""Prepare unseen generators and matched image edits, without fitting any model."""
import argparse
from pathlib import Path
from prepare_verified import pack
import pandas as pd

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,default=Path("verified"))
    p.add_argument("--cache",type=Path,default=Path("verified/cache"))
    p.add_argument("--only-unseen", action="store_true")
    args=p.parse_args()
    dest=args.out/"v2"
    fresh=pd.read_csv(dest/"fresh.csv")
    for mode in (() if args.only_unseen else ("jpeg50","resize","blur")):
        key="fresh_"+mode
        fresh.to_csv(dest/(key+".csv"),index=False)
        pack(args.root,args.cache,key,fresh,mode=mode)
    unseen=pd.read_csv(dest/"unseen.csv")
    pack(args.root,args.cache,"unseen",unseen)
