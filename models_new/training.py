"""Independent trainer for BTR-MVCL experiments under outputs_new/."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch import Tensor, nn
from torch_geometric.loader import NeighborLoader

from bitguard.config import load_yaml, save_yaml
from bitguard.evaluation.metrics import compute_metrics
from bitguard.utils import seed_everything

from .btr_mvcl import (
    ADDRESS_EDGE,
    ADDRESS_REVERSE_EDGE,
    INPUT_EDGE,
    INPUT_REVERSE_EDGE,
    OUTPUT_EDGE,
    OUTPUT_REVERSE_EDGE,
    BTRMVCL,
)


def _progress(message: str) -> None:
    print(f"[btr-train] {message}", flush=True)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _run_id(name: str, seed: int) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{name}_seed{seed}_{stamp}"


def _config_fingerprint(config: dict[str, Any]) -> str:
    canonical = json.dumps(config, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    """Atomically replace an epoch checkpoint after the new file is complete."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _capture_rng_state(loader: NeighborLoader) -> dict[str, Any]:
    generator = getattr(loader, "generator", None)
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "loader_generator": generator.get_state() if isinstance(generator, torch.Generator) else None,
    }


def _restore_rng_state(state: dict[str, Any], loader: NeighborLoader) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    generator = getattr(loader, "generator", None)
    if isinstance(generator, torch.Generator) and state.get("loader_generator") is not None:
        generator.set_state(state["loader_generator"])


def _input_ids(graph: Any, mask_name: str) -> Tensor:
    storage = graph["address"]
    mask = storage[mask_name]
    return mask.nonzero(as_tuple=False).flatten()


def _development_split(
    graph: Any,
    validation_fraction: float,
    seed: int,
) -> tuple[Tensor, Tensor]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("training.validation_fraction must satisfy 0 < value < 1")
    train_ids = _input_ids(graph, "train_labeled_mask").numpy()
    labels = graph["address"].y[train_ids].numpy()
    fit, validation = train_test_split(
        train_ids,
        test_size=validation_fraction,
        random_state=seed,
        shuffle=True,
        stratify=labels,
    )
    return torch.from_numpy(fit), torch.from_numpy(validation)


def _subsample_stratified(
    ids: Tensor,
    labels: Tensor,
    fraction: float,
    seed: int,
) -> Tensor:
    if not 0.0 < fraction <= 1.0:
        raise ValueError("training.train_labeled_fraction must satisfy 0 < value <= 1")
    if fraction == 1.0:
        return ids
    generator = torch.Generator().manual_seed(seed)
    pieces: list[Tensor] = []
    for label in (0, 1):
        selected = ids[labels[ids].eq(label)]
        count = max(1, round(selected.numel() * fraction))
        order = torch.randperm(selected.numel(), generator=generator)[:count]
        pieces.append(selected[order])
    joined = torch.cat(pieces)
    return joined[torch.randperm(joined.numel(), generator=generator)]


BLOCK_POSITION_FEATURES = {
    "first_block_appeared_in",
    "last_block_appeared_in",
    "first_sent_block",
    "first_received_block",
}


def _apply_input_ablation(
    graph: Any,
    data_report: dict[str, Any],
    model_params: dict[str, Any],
) -> Any:
    """Apply information ablations without changing model dimensionality."""

    mode = str(model_params.get("input_ablation", "none"))
    valid = {"none", "no_robust_deviation", "no_block_position"}
    if mode not in valid:
        raise ValueError(f"input_ablation must be one of {sorted(valid)}")
    if mode == "none":
        return graph

    base_count = int(data_report["relation_feature_count"])
    relation_x = graph["address"].x.clone()
    behavior_x = graph["address"].behavior_x.clone()
    if int(behavior_x.size(1)) != base_count * 2:
        raise ValueError("Expected behavior_x to contain raw and robust-deviation halves")

    if mode == "no_robust_deviation":
        behavior_x[:, base_count:] = 0.0
    else:
        feature_names = [str(value) for value in data_report["feature_names"]]
        missing = sorted(BLOCK_POSITION_FEATURES.difference(feature_names))
        if missing:
            raise ValueError(f"Missing block-position features: {missing}")
        indexes = [
            index for index, name in enumerate(feature_names)
            if name in BLOCK_POSITION_FEATURES
        ]
        index_tensor = torch.tensor(indexes, dtype=torch.long)
        robust_tensor = index_tensor + base_count
        relation_x[:, index_tensor] = 0.0
        behavior_x[:, index_tensor] = 0.0
        behavior_x[:, robust_tensor] = 0.0

    graph["address"].x = relation_x
    graph["address"].behavior_x = behavior_x
    return graph


def _prepare_graph_for_model(
    graph: Any,
    data_config: dict[str, Any],
    model_params: dict[str, Any],
) -> Any:
    """Attach the address projection only for the matching ablation."""

    if str(model_params.get("relation_mode", "transaction")) not in {"address_projection", "gcn", "gat", "graphsage"}:
        return graph
    source_config_path = data_config.get("source_data_config")
    if not source_config_path:
        raise ValueError("The BTR data config has no source_data_config")
    source_config = load_yaml(source_config_path)
    projection_path = Path(source_config["processed_dir"]) / "actor_graph_full.pt"
    if not projection_path.exists():
        raise FileNotFoundError(f"Address projection graph not found: {projection_path}")
    projection = torch.load(projection_path, map_location="cpu", weights_only=False)
    if int(projection.num_nodes) != int(graph["address"].num_nodes):
        raise ValueError("Address projection and BTR graph have different node counts")
    edge_index = projection.edge_index.long()
    graph[ADDRESS_EDGE].edge_index = edge_index
    graph[ADDRESS_REVERSE_EDGE].edge_index = edge_index.flip(0)
    return graph


def _active_edge_types(model_params: dict[str, Any]) -> set[tuple[str, str, str]]:
    if str(model_params.get("task_mode", "full")) == "behavior_only":
        return set()
    if str(model_params.get("relation_mode", "transaction")) in {"address_projection", "gcn", "gat", "graphsage"}:
        return {ADDRESS_EDGE, ADDRESS_REVERSE_EDGE}
    return {INPUT_EDGE, INPUT_REVERSE_EDGE, OUTPUT_EDGE, OUTPUT_REVERSE_EDGE}


def _neighbor_loader(
    graph: Any,
    ids: Tensor,
    num_neighbors: list[int],
    batch_size: int,
    shuffle: bool,
    seed: int,
    active_edge_types: set[tuple[str, str, str]] | None = None,
) -> NeighborLoader:
    if active_edge_types is None:
        active_edge_types = set(graph.edge_types)
    disabled = [0] * len(num_neighbors)
    neighbor_spec = {
        edge_type: num_neighbors if edge_type in active_edge_types else disabled
        for edge_type in graph.edge_types
    }
    generator = torch.Generator().manual_seed(seed)
    return NeighborLoader(
        graph,
        input_nodes=("address", ids),
        num_neighbors=neighbor_spec,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        filter_per_worker=False,
    )


def _forward(model: BTRMVCL, batch: Any, stochastic_views: bool) -> dict[str, Tensor]:
    return model(
        behavior_x=batch["address"].behavior_x,
        relation_x=batch["address"].x,
        transaction_x=batch["transaction"].x,
        edge_index_dict=batch.edge_index_dict,
        stochastic_views=stochastic_views,
    )


def _alignment_with_variance(first: Tensor, second: Tensor) -> Tensor:
    first = nn.functional.normalize(first, dim=-1)
    second = nn.functional.normalize(second, dim=-1)
    alignment = 1.0 - nn.functional.cosine_similarity(first, second, dim=-1).mean()
    if first.size(0) < 2:
        return alignment
    first_std = first.std(dim=0, unbiased=False)
    second_std = second.std(dim=0, unbiased=False)
    variance = 0.5 * (
        nn.functional.relu(0.1 - first_std).mean()
        + nn.functional.relu(0.1 - second_std).mean()
    )
    return alignment + 0.1 * variance


def _effective_number_weights(class_counts: Tensor, beta: float) -> Tensor:
    """Effective-number class weights, normalized to sum 2 (paper Eqs. 31-32)."""

    counts = class_counts.double()
    raw = (1.0 - beta) / (1.0 - beta ** counts)
    return (2.0 * raw / raw.sum()).float()


def _supervised_loss(
    logits: Tensor,
    targets: Tensor,
    variant: str,
    class_weights: Tensor | None,
    gamma: float,
) -> Tensor:
    """Supervised classification loss: plain CE, focal, or CBFL (paper Eqs. 31-34)."""

    if variant == "ce":
        return nn.functional.cross_entropy(logits, targets)
    probabilities = torch.softmax(logits, dim=-1)
    target_prob = probabilities.gather(1, targets.unsqueeze(1)).squeeze(1)
    log_prob = torch.log(target_prob.clamp_min(1e-12))
    focal = (1.0 - target_prob).pow(gamma) * log_prob
    if variant == "focal":
        return -focal.mean()
    if variant == "cbfl":
        if class_weights is None:
            raise ValueError("CBFL requires effective-number class weights")
        per_example = class_weights.gather(0, targets) * focal
        return -per_example.mean()
    raise ValueError(f"Unknown supervised loss variant: {variant}")


def _losses(
    output: dict[str, Tensor],
    targets: Tensor,
    seed_count: int,
    weights: dict[str, float],
    supervised: dict[str, Any],
) -> tuple[Tensor, dict[str, float]]:
    final_loss = _supervised_loss(output["logits"][:seed_count], targets, **supervised)
    behavior_loss = _supervised_loss(
        output["behavior_logits"][:seed_count], targets, **supervised
    )
    relation_loss = _supervised_loss(
        output["relation_logits"][:seed_count], targets, **supervised
    )
    stability_loss = nn.functional.mse_loss(
        output["stability_prediction"], output["stability_target"]
    )
    view_consistency = _alignment_with_variance(
        output["global_projection_one"], output["global_projection_two"]
    )
    relation_shared = 0.5 * (
        output["local_projection"]
        + 0.5
        * (output["global_projection_one"] + output["global_projection_two"])
    )
    cross_view = _alignment_with_variance(
        output["behavior_projection"], relation_shared
    )
    total = (
        final_loss
        + weights.get("behavior_aux", 0.25) * behavior_loss
        + weights.get("relation_aux", 0.25) * relation_loss
        + weights.get("stability", 0.10) * stability_loss
        + weights.get(
            "view_consistency", weights.get("kg_consistency", 0.10)
        ) * view_consistency
        + weights.get("cross_view", 0.05) * cross_view
    )
    values = {
        "loss": float(total.detach().cpu()),
        "final_loss": float(final_loss.detach().cpu()),
        "behavior_loss": float(behavior_loss.detach().cpu()),
        "relation_loss": float(relation_loss.detach().cpu()),
        "stability_loss": float(stability_loss.detach().cpu()),
        "view_consistency_loss": float(view_consistency.detach().cpu()),
        "cross_view_loss": float(cross_view.detach().cpu()),
    }
    return total, values


@torch.no_grad()
def _predict(
    model: BTRMVCL,
    graph: Any,
    ids: Tensor,
    num_neighbors: list[int],
    batch_size: int,
    device: torch.device,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    loader = _neighbor_loader(
        graph,
        ids,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        active_edge_types=_active_edge_types(
            {"task_mode": model.task_mode, "relation_mode": model.relation_mode}
        ),
    )
    model.eval()
    node_ids: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    behavior_scores: list[np.ndarray] = []
    relation_scores: list[np.ndarray] = []
    for batch in loader:
        batch = batch.to(device)
        count = int(batch["address"].batch_size)
        output = _forward(model, batch, stochastic_views=False)
        node_ids.append(batch["address"].n_id[:count].cpu().numpy())
        scores.append(output["logits"][:count].softmax(dim=-1)[:, 1].cpu().numpy())
        behavior_scores.append(
            output["behavior_logits"][:count].softmax(dim=-1)[:, 1].cpu().numpy()
        )
        relation_scores.append(
            output["relation_logits"][:count].softmax(dim=-1)[:, 1].cpu().numpy()
        )
    return (
        np.concatenate(node_ids),
        np.concatenate(scores),
        np.concatenate(behavior_scores),
        np.concatenate(relation_scores),
    )


def _metrics(graph: Any, ids: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    labels = graph["address"].y[torch.from_numpy(ids)].numpy()
    return compute_metrics(labels, scores)


def _prediction_frame(
    graph: Any,
    ids: np.ndarray,
    scores: np.ndarray,
    behavior_scores: np.ndarray,
    relation_scores: np.ndarray,
    split: str,
) -> pd.DataFrame:
    labels = graph["address"].y[torch.from_numpy(ids)].numpy()
    return pd.DataFrame(
        {
            "node_id": ids,
            "label": labels,
            "split": split,
            "risk_score": scores,
            "behavior_risk_score": behavior_scores,
            "relation_risk_score": relation_scores,
            "prediction": (scores >= 0.5).astype(np.int8),
        }
    )


def run_btr_experiment(config_path: str | Path) -> dict[str, Any]:
    config = load_yaml(config_path)
    data_config = load_yaml(config["experiment"]["data_config"])
    artifact_path = Path(data_config["artifact_path"])
    report_path = Path(data_config["report_path"])
    if not artifact_path.exists() or not report_path.exists():
        raise FileNotFoundError(
            "BTR data artifact is missing; run scripts_new/prepare_btr_graph.py first"
        )
    model_params = dict(config.get("model", {}).get("params", {}))
    graph = torch.load(artifact_path, map_location="cpu", weights_only=False)
    graph = _prepare_graph_for_model(graph, data_config, model_params)
    data_report = json.loads(report_path.read_text(encoding="utf-8"))
    graph = _apply_input_ablation(graph, data_report, model_params)
    seed = int(config["experiment"].get("seed", 42))
    seed_everything(seed)
    run_started = time.perf_counter()
    training = config.get("training", {})
    selection_mode = str(training.get("selection_mode", "internal_validation"))
    all_train_ids = _input_ids(graph, "train_labeled_mask")
    if selection_mode == "internal_validation":
        train_ids, validation_ids = _development_split(
            graph,
            validation_fraction=float(training.get("validation_fraction", 0.10)),
            seed=int(training.get("validation_seed", 42)),
        )
    elif selection_mode == "fixed_epochs":
        train_ids = all_train_ids
        validation_ids = torch.empty(0, dtype=torch.long)
    else:
        raise ValueError("training.selection_mode must be internal_validation or fixed_epochs")
    train_ids = _subsample_stratified(
        train_ids,
        graph["address"].y,
        fraction=float(training.get("train_labeled_fraction", 1.0)),
        seed=seed,
    )

    feature_groups = data_report["behavior_feature_groups"]
    if str(model_params.get("feature_groups_override", "semantic")) == "single_group":
        feature_groups = [list(range(int(data_report["behavior_feature_count"])))]
    model = BTRMVCL(
        behavior_channels=int(data_report["behavior_feature_count"]),
        relation_channels=int(data_report["relation_feature_count"]),
        transaction_channels=int(data_report["transaction_feature_count"]),
        feature_groups=feature_groups,
        **model_params,
    )
    device = _device()
    model = model.to(device)
    batch_size = int(training.get("batch_size", 512))
    evaluation_batch_size = int(training.get("evaluation_batch_size", batch_size * 2))
    num_neighbors = [int(value) for value in training.get("num_neighbors", [12, 8, 6, 4])]
    relation_blocks = int(model_params.get("relation_blocks", 2))
    task_mode = str(model_params.get("task_mode", "full"))
    relation_mode = str(model_params.get("relation_mode", "transaction"))
    hops_per_block = 1 if relation_mode in {"address_projection", "gcn", "gat", "graphsage"} else 2
    required_hops = 0 if task_mode == "behavior_only" else relation_blocks * hops_per_block
    if len(num_neighbors) < required_hops:
        raise ValueError(
            f"num_neighbors needs at least {required_hops} hops for this relation encoder"
        )
    active_edges = _active_edge_types(model_params)
    loader = _neighbor_loader(
        graph,
        train_ids,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        active_edge_types=active_edges,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training.get("learning_rate", 1e-3)),
        weight_decay=float(training.get("weight_decay", 1e-4)),
    )
    weights = dict(training.get("loss_weights", {}))
    loss_variant = str(training.get("loss_variant", "ce"))
    if loss_variant not in {"ce", "focal", "cbfl"}:
        raise ValueError("training.loss_variant must be one of: ce, focal, cbfl")
    cbfl_beta = float(training.get("cbfl_beta", 0.999))
    cbfl_gamma = float(training.get("cbfl_gamma", 2.0))
    fit_counts = torch.bincount(graph["address"].y[all_train_ids], minlength=2)
    class_weights: Tensor | None = None
    if loss_variant == "cbfl":
        class_weights = _effective_number_weights(fit_counts, cbfl_beta).to(device)
    supervised = {
        "variant": loss_variant,
        "class_weights": class_weights,
        "gamma": cbfl_gamma,
    }
    epochs = int(training.get("epochs", 100))
    patience = int(training.get("patience", 15))
    min_delta = float(training.get("min_delta", 1e-5))
    best_value = float("-inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history: list[dict[str, float]] = []
    name = str(config["experiment"]["name"])
    output_root = Path(config["experiment"].get("output_root", "outputs_new"))
    resume_enabled = bool(training.get("resume", True))
    resume_path = output_root / "resume" / f"{name}_seed{seed}.pt"
    config_fingerprint = _config_fingerprint(config)
    start_epoch = 1
    accumulated_elapsed = 0.0
    if resume_enabled and resume_path.exists():
        resume = torch.load(resume_path, map_location="cpu", weights_only=False)
        if resume.get("config_fingerprint") != config_fingerprint:
            raise ValueError(
                f"Resume checkpoint configuration mismatch: {resume_path}"
            )
        model.load_state_dict(resume["model_state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        best_state = resume["best_state_dict"]
        best_value = float(resume["best_value"])
        best_epoch = int(resume["best_epoch"])
        stale = int(resume["stale"])
        history = list(resume["history"])
        accumulated_elapsed = float(resume.get("elapsed_seconds", 0.0))
        start_epoch = int(resume["completed_epoch"]) + 1
        _restore_rng_state(resume["rng_state"], loader)
        _progress(
            f"resumed {name} from epoch {start_epoch - 1:03d}/{epochs:03d}; "
            f"checkpoint={resume_path}"
        )
    train_counts = torch.bincount(graph["address"].y[train_ids], minlength=2)
    _progress(
        f"device={device}, train={len(train_ids):,} "
        f"(licit={int(train_counts[0]):,}, illicit={int(train_counts[1]):,}), "
        f"validation={len(validation_ids):,}, epochs={epochs}, batch={batch_size}, "
        f"hetero_neighbors={num_neighbors}, loss={loss_variant}"
        + (f", class_weights={class_weights.tolist()}" if class_weights is not None else "")
    )

    for epoch in range(start_epoch, epochs + 1):
        started = time.perf_counter()
        model.train()
        batch_values: list[dict[str, float]] = []
        for batch in loader:
            batch = batch.to(device)
            count = int(batch["address"].batch_size)
            targets = batch["address"].y[:count]
            optimizer.zero_grad(set_to_none=True)
            output = _forward(model, batch, stochastic_views=True)
            loss, values = _losses(output, targets, count, weights, supervised)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError(
                    f"Non-finite training loss at epoch {epoch}: {values}"
                )
            loss.backward()
            gradient_clip = float(training.get("gradient_clip", 2.0))
            nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            batch_values.append(values)
        row = {
            key: float(np.mean([values[key] for values in batch_values]))
            for key in batch_values[0]
        }
        row["epoch"] = float(epoch)
        row["epoch_seconds"] = float(time.perf_counter() - started)

        if selection_mode == "internal_validation":
            val_ids, val_scores, _, _ = _predict(
                model,
                graph,
                validation_ids,
                num_neighbors,
                evaluation_batch_size,
                device,
                seed,
            )
            validation_metrics = _metrics(graph, val_ids, val_scores)
            row.update(
                {
                    "val_illicit_precision": validation_metrics["illicit_precision"],
                    "val_illicit_recall": validation_metrics["illicit_recall"],
                    "val_illicit_f1": validation_metrics["illicit_f1"],
                    "val_macro_f1": validation_metrics["macro_f1"],
                    "val_pr_auc": validation_metrics["pr_auc"],
                }
            )
            current = float(validation_metrics["pr_auc"])
            if current > best_value + min_delta:
                best_value = current
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                stale = 0
            else:
                stale += 1
            _progress(
                f"epoch {epoch:03d}/{epochs:03d} loss={row['loss']:.5f} "
                f"val_f1={validation_metrics['illicit_f1']:.4f} "
                f"val_pr_auc={validation_metrics['pr_auc']:.4f} "
                f"time={row['epoch_seconds']:.1f}s patience={stale}/{patience}"
            )
        else:
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            _progress(
                f"epoch {epoch:03d}/{epochs:03d} loss={row['loss']:.5f} "
                f"time={row['epoch_seconds']:.1f}s selection=fixed_epochs"
            )
        history.append(row)
        if resume_enabled:
            _atomic_torch_save(
                {
                    "version": 1,
                    "config_fingerprint": config_fingerprint,
                    "completed_epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_state_dict": best_state,
                    "best_value": best_value,
                    "best_epoch": best_epoch,
                    "stale": stale,
                    "history": history,
                    "rng_state": _capture_rng_state(loader),
                    "elapsed_seconds": accumulated_elapsed
                    + float(time.perf_counter() - run_started),
                },
                resume_path,
            )
        if selection_mode == "internal_validation" and stale >= patience:
            _progress(f"early stopping at epoch {epoch}; best_epoch={best_epoch}")
            break

    model.load_state_dict(best_state)
    run_id = _run_id(name, seed)
    checkpoint_dir = output_root / "checkpoints" / run_id
    prediction_dir = output_root / "predictions"
    metric_dir = output_root / "metrics" / run_id
    for directory in (checkpoint_dir, prediction_dir, metric_dir):
        directory.mkdir(parents=True, exist_ok=True)
    save_yaml(config, checkpoint_dir / "config.yaml")
    pd.DataFrame(history).to_csv(checkpoint_dir / "history.csv", index=False)
    torch.save(
        {
            "state_dict": model.cpu().state_dict(),
            "model_params": model_params,
            "data_report": data_report,
            "best_epoch": best_epoch,
        },
        checkpoint_dir / "model.pt",
    )
    model = model.to(device)

    prediction_frames: list[pd.DataFrame] = []
    metrics: dict[str, Any] = {}
    if validation_ids.numel():
        ids, scores, behavior_scores, relation_scores = _predict(
            model,
            graph,
            validation_ids,
            num_neighbors,
            evaluation_batch_size,
            device,
            seed,
        )
        metrics["validation"] = _metrics(graph, ids, scores)
        prediction_frames.append(
            _prediction_frame(
                graph, ids, scores, behavior_scores, relation_scores, "development_val"
            )
        )
    if bool(config.get("evaluation", {}).get("evaluate_test", False)):
        test_ids = _input_ids(graph, "test_labeled_mask")
        ids, scores, behavior_scores, relation_scores = _predict(
            model,
            graph,
            test_ids,
            num_neighbors,
            evaluation_batch_size,
            device,
            seed,
        )
        metrics["test"] = _metrics(graph, ids, scores)
        prediction_frames.append(
            _prediction_frame(graph, ids, scores, behavior_scores, relation_scores, "test")
        )

    predictions_path = prediction_dir / f"{run_id}.parquet"
    if prediction_frames:
        pd.concat(prediction_frames, ignore_index=True).to_parquet(
            predictions_path, index=False
        )
    metrics_path = metric_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "run_id": run_id,
        "seed": seed,
        "selection_mode": selection_mode,
        "best_epoch": best_epoch,
        "test_labels_used_for_model_selection": False,
        "checkpoint_dir": str(checkpoint_dir),
        "predictions": str(predictions_path) if prediction_frames else None,
        "metrics": metrics,
        "metrics_path": str(metrics_path),
        "model_params": model_params,
        "loss_weights": weights,
        "loss_variant": loss_variant,
        "cbfl_beta": cbfl_beta if loss_variant == "cbfl" else None,
        "cbfl_gamma": cbfl_gamma if loss_variant in {"cbfl", "focal"} else None,
        "class_counts": fit_counts.tolist(),
        "class_weights": class_weights.tolist() if class_weights is not None else None,
        "elapsed_seconds": accumulated_elapsed + float(time.perf_counter() - run_started),
        "resumed_from_epoch": start_epoch - 1,
    }
    (checkpoint_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if resume_enabled and resume_path.exists():
        resume_path.unlink()
    _progress(f"completed {run_id}; best_epoch={best_epoch}")
    return manifest
