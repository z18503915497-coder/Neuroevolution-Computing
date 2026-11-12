# -*- coding: utf-8 -*-
"""Download and convert a Planetoid graph to the project's portable ``.npz``.

Run this once with an interpreter that has scipy (the course environment's
system Python does).  Training itself only needs numpy and torch.
"""
from __future__ import annotations

import argparse
import json

from .datasets import convert_raw, download_raw, raw_dir, raw_fingerprint


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a Planetoid dataset")
    parser.add_argument("--name", default="citeseer", choices=["cora", "citeseer", "pubmed"])
    parser.add_argument("--root", required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.download:
        hashes = download_raw(args.root, args.name)
        print(json.dumps({"downloaded": hashes}, ensure_ascii=False, indent=2))
    fingerprint = raw_fingerprint(args.root, args.name)
    meta = convert_raw(args.root, args.name, overwrite=args.overwrite)
    print(
        json.dumps(
            {
                "name": meta["name"],
                "num_nodes": meta["num_nodes"],
                "num_features": meta["num_features"],
                "num_classes": meta["num_classes"],
                "num_edges": meta["stats"]["num_edges"],
                "h_edge": meta["stats"]["h_edge"],
                "h_random": meta["stats"]["h_random"],
                "h_degree": meta["stats"]["h_degree"],
                "mask_counts": meta["stats"]["mask_counts"],
                "raw_fingerprint": fingerprint["fingerprint"],
                "data_fingerprint": meta["data_fingerprint"],
                "processed": meta["processed_path"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
