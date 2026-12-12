#!/usr/bin/env python3
"""Train one BTR-MVCL configuration without touching archived outputs."""

from __future__ import annotations

import argparse
import json

from models_new.training import run_btr_experiment


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    manifest = run_btr_experiment(args.config)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
