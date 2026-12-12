#!/usr/bin/env python3
"""Create or validate the derived BTR heterogeneous graph."""

from __future__ import annotations

import argparse
import json

from bitguard.config import load_yaml
from models_new.data import check_btr_graph, prepare_btr_graph


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs_new/data_btr_fixed_70_30.yaml")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = load_yaml(args.config)
    try:
        report = (
            check_btr_graph(config)
            if args.check_only
            else prepare_btr_graph(config, overwrite=args.force)
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"BTR_DATA_PREPARATION_BLOCKED: {exc}")
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
