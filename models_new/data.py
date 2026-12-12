"""Build the derived BTR address--transaction heterogeneous graph."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from bitguard.config import load_yaml
from bitguard.data.manifest import verify_raw_manifest


GROUP_ORDER = ["activity", "amount", "fees", "timing", "counterparty", "other"]


def _progress(message: str) -> None:
    print(f"[btr-data] {message}", flush=True)


def _feature_group(name: str) -> str:
    lowered = name.lower()
    if "fee" in lowered:
        return "fees"
    if "blocks_btwn" in lowered or "block_appeared" in lowered or "lifetime" in lowered:
        return "timing"
    if "address" in lowered or "addr" in lowered:
        return "counterparty"
    if "btc" in lowered or "sent_" in lowered or "received_" in lowered:
        return "amount"
    if "tx" in lowered or "timestep" in lowered:
        return "activity"
    return "other"


def _group_indexes(feature_names: list[str]) -> tuple[list[str], list[list[int]]]:
    base_groups: dict[str, list[int]] = {name: [] for name in GROUP_ORDER}
    for index, name in enumerate(feature_names):
        base_groups[_feature_group(name)].append(index)
    offset = len(feature_names)
    names: list[str] = []
    indexes: list[list[int]] = []
    for name in GROUP_ORDER:
        base = base_groups[name]
        if not base:
            continue
        names.append(name)
        indexes.append(base + [offset + index for index in base])
    return names, indexes


def _robust_behavior_features(
    raw_nodes: pd.DataFrame,
    scaled_nodes: pd.DataFrame,
    feature_names: list[str],
) -> tuple[np.ndarray, dict[str, list[float]]]:
    raw = raw_nodes[feature_names].to_numpy(dtype=np.float64, copy=True)
    transformed = np.sign(raw) * np.log1p(np.abs(raw))
    training_licit = raw_nodes["split"].eq("train") & raw_nodes["label"].eq(0)
    reference = transformed[training_licit.to_numpy()]
    if reference.size == 0:
        raise ValueError("BTR robust features require labeled licit training addresses")
    median = np.nanmedian(reference, axis=0)
    lower = np.nanpercentile(reference, 25, axis=0)
    upper = np.nanpercentile(reference, 75, axis=0)
    scale = upper - lower
    scale = np.where(np.isfinite(scale) & (scale > 1e-8), scale, 1.0)
    transformed = np.where(np.isfinite(transformed), transformed, median)
    deviation = np.clip((transformed - median) / scale, -20.0, 20.0).astype(np.float32)
    scaled = scaled_nodes[feature_names].to_numpy(dtype=np.float32, copy=True)
    behavior = np.concatenate([scaled, deviation], axis=1)
    if not np.isfinite(behavior).all():
        raise ValueError("Behavior features contain NaN or infinity")
    return behavior, {"median": median.tolist(), "iqr": scale.tolist()}


def _config_fingerprint(config: dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def prepare_btr_graph(config: dict[str, Any], overwrite: bool = False) -> dict[str, Any]:
    source_config = load_yaml(config["source_data_config"])
    output_path = Path(config["artifact_path"])
    report_path = Path(config["report_path"])
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"BTR artifact already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    verified = verify_raw_manifest(source_config)
    processed = Path(source_config["processed_dir"])
    interim = Path(source_config["interim_dir"])
    scaled_nodes = pd.read_parquet(processed / "actors_scaled.parquet").sort_values("node_id")
    raw_nodes = pd.read_parquet(interim / "actors_raw.parquet").sort_values("node_id")
    feature_names = pd.read_csv(processed / "feature_names.csv")["feature"].astype(str).tolist()
    if not scaled_nodes["node_id"].reset_index(drop=True).equals(
        raw_nodes["node_id"].reset_index(drop=True)
    ):
        raise ValueError("Raw and scaled node tables are not aligned")
    behavior_x, robust_report = _robust_behavior_features(
        raw_nodes, scaled_nodes, feature_names
    )
    group_names, feature_groups = _group_indexes(feature_names)

    raw_dir = Path(source_config["raw_dir"])
    files = source_config["files"]
    address_column = source_config["columns"]["address"]
    _progress("reading address--transaction relations")
    address_transaction = pd.read_csv(
        raw_dir / files["address_transaction_edges"],
        dtype={"input_address": str, "txId": str},
    )[["input_address", "txId"]]
    transaction_address = pd.read_csv(
        raw_dir / files["transaction_address_edges"],
        dtype={"output_address": str, "txId": str},
    )[["txId", "output_address"]]
    address_transaction = address_transaction.drop_duplicates(ignore_index=True)
    transaction_address = transaction_address.drop_duplicates(ignore_index=True)

    removed_self_change = 0
    if bool(config.get("remove_self_change_outputs", True)):
        input_pairs = pd.MultiIndex.from_frame(
            address_transaction.rename(columns={"input_address": "address"})[
                ["txId", "address"]
            ]
        )
        output_pairs = pd.MultiIndex.from_frame(
            transaction_address.rename(columns={"output_address": "address"})[
                ["txId", "address"]
            ]
        )
        self_change = output_pairs.isin(input_pairs)
        removed_self_change = int(self_change.sum())
        transaction_address = transaction_address.loc[~self_change].reset_index(drop=True)

    address_to_id = scaled_nodes.set_index(address_column)["node_id"]
    input_ids = address_transaction["input_address"].map(address_to_id)
    output_ids = transaction_address["output_address"].map(address_to_id)
    missing_inputs = int(input_ids.isna().sum())
    missing_outputs = int(output_ids.isna().sum())
    address_transaction = address_transaction.loc[input_ids.notna()].reset_index(drop=True)
    input_ids = input_ids.loc[input_ids.notna()].astype(np.int64).to_numpy()
    transaction_address = transaction_address.loc[output_ids.notna()].reset_index(drop=True)
    output_ids = output_ids.loc[output_ids.notna()].astype(np.int64).to_numpy()

    all_transaction_ids = pd.concat(
        [address_transaction["txId"], transaction_address["txId"]],
        ignore_index=True,
    )
    transaction_codes, transaction_values = pd.factorize(all_transaction_ids, sort=True)
    input_transaction_ids = transaction_codes[: len(address_transaction)].astype(np.int64)
    output_transaction_ids = transaction_codes[len(address_transaction) :].astype(np.int64)
    num_transactions = int(len(transaction_values))

    input_counts = np.bincount(input_transaction_ids, minlength=num_transactions).astype(np.float32)
    output_counts = np.bincount(output_transaction_ids, minlength=num_transactions).astype(np.float32)
    total_counts = input_counts + output_counts
    transaction_x = np.stack(
        [
            np.log1p(input_counts),
            np.log1p(output_counts),
            (output_counts - input_counts) / (total_counts + 1.0),
        ],
        axis=1,
    )
    transaction_mean = transaction_x.mean(axis=0)
    transaction_scale = transaction_x.std(axis=0)
    transaction_scale = np.where(transaction_scale > 1e-8, transaction_scale, 1.0)
    transaction_x = ((transaction_x - transaction_mean) / transaction_scale).astype(np.float32)

    data = HeteroData()
    data["address"].x = torch.from_numpy(
        scaled_nodes[feature_names].to_numpy(dtype=np.float32, copy=True)
    )
    data["address"].behavior_x = torch.from_numpy(behavior_x)
    data["address"].y = torch.from_numpy(scaled_nodes["label"].to_numpy(np.int64))
    data["address"].node_id = torch.from_numpy(scaled_nodes["node_id"].to_numpy(np.int64))
    for split_name in ("train", "val", "test"):
        mask = scaled_nodes["split"].eq(split_name).to_numpy()
        data["address"][f"{split_name}_mask"] = torch.from_numpy(mask)
        data["address"][f"{split_name}_labeled_mask"] = torch.from_numpy(mask) & data[
            "address"
        ].y.ge(0)
    data["transaction"].x = torch.from_numpy(transaction_x)

    input_edge = torch.from_numpy(
        np.stack([input_ids, input_transaction_ids], axis=0)
    ).long()
    output_edge = torch.from_numpy(
        np.stack([output_transaction_ids, output_ids], axis=0)
    ).long()
    data[("address", "inputs", "transaction")].edge_index = input_edge
    data[("transaction", "has_input", "address")].edge_index = input_edge.flip(0)
    data[("transaction", "outputs", "address")].edge_index = output_edge
    data[("address", "receives_from", "transaction")].edge_index = output_edge.flip(0)
    data.btr_schema_version = 1
    data.transductive = bool(source_config.get("split", {}).get("transductive_full_graph", False))

    temporary = output_path.with_suffix(output_path.suffix + ".tmp")
    torch.save(data, temporary)
    temporary.replace(output_path)
    report: dict[str, Any] = {
        "schema_version": 1,
        "config_fingerprint": _config_fingerprint(config),
        "source_data_config": config["source_data_config"],
        "raw_manifest_files_verified": len(verified),
        "artifact_path": str(output_path),
        "addresses": int(data["address"].num_nodes),
        "transactions": num_transactions,
        "input_edges": int(input_edge.size(1)),
        "output_edges": int(output_edge.size(1)),
        "removed_self_change_outputs": removed_self_change,
        "missing_input_addresses": missing_inputs,
        "missing_output_addresses": missing_outputs,
        "relation_feature_count": len(feature_names),
        "behavior_feature_count": int(behavior_x.shape[1]),
        "transaction_feature_count": int(transaction_x.shape[1]),
        "feature_names": feature_names,
        "behavior_group_names": group_names,
        "behavior_feature_groups": feature_groups,
        "robust_reference": robust_report,
        "transaction_scaler": {
            "mean": transaction_mean.tolist(),
            "scale": transaction_scale.tolist(),
        },
        "split_counts": {
            name: int(data["address"][f"{name}_labeled_mask"].sum())
            for name in ("train", "val", "test")
        },
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _progress(
        f"saved addresses={report['addresses']:,}, transactions={num_transactions:,}, "
        f"typed_edges={input_edge.size(1) + output_edge.size(1):,}"
    )
    return report


def check_btr_graph(config: dict[str, Any]) -> dict[str, Any]:
    output_path = Path(config["artifact_path"])
    report_path = Path(config["report_path"])
    if not output_path.exists() or not report_path.exists():
        raise FileNotFoundError("BTR graph artifact or report is missing")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("config_fingerprint") != _config_fingerprint(config):
        raise ValueError("BTR graph configuration fingerprint does not match")
    source_config = load_yaml(config["source_data_config"])
    verified = verify_raw_manifest(source_config)
    data = torch.load(output_path, map_location="cpu", weights_only=False)
    required = {
        ("address", "inputs", "transaction"),
        ("transaction", "has_input", "address"),
        ("transaction", "outputs", "address"),
        ("address", "receives_from", "transaction"),
    }
    if not required.issubset(set(data.edge_types)):
        raise ValueError("BTR graph is missing required typed relations")
    if data["address"].behavior_x.size(0) != data["address"].num_nodes:
        raise ValueError("BTR behavior features do not match address nodes")
    if not bool(torch.isfinite(data["address"].behavior_x).all()):
        raise ValueError("BTR behavior features contain NaN or infinity")
    return {
        "artifact_path": str(output_path),
        "addresses": int(data["address"].num_nodes),
        "transactions": int(data["transaction"].num_nodes),
        "edge_types": [list(value) for value in data.edge_types],
        "raw_manifest_files_verified": len(verified),
        "report": report,
    }
