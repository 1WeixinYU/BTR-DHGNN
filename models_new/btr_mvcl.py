"""Behavior--transaction relation direction-aware heterogeneous network.

The behavior branch only encodes the target address attributes.  The relation
branch uses typed address--transaction messages and deliberately has no ego
residual, so its representation is derived from transaction counterparties.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv, GATConv, SAGEConv


EdgeType = tuple[str, str, str]

INPUT_EDGE: EdgeType = ("address", "inputs", "transaction")
INPUT_REVERSE_EDGE: EdgeType = ("transaction", "has_input", "address")
OUTPUT_EDGE: EdgeType = ("transaction", "outputs", "address")
OUTPUT_REVERSE_EDGE: EdgeType = ("address", "receives_from", "transaction")
ADDRESS_EDGE: EdgeType = ("address", "transfers_to", "address")
ADDRESS_REVERSE_EDGE: EdgeType = ("address", "receives_transfer_from", "address")


def _aggregate_stats(
    source_x: Tensor,
    edge_index: Tensor,
    num_targets: int,
) -> Tensor:
    """Return target-wise mean, max and standard deviation."""

    width = int(source_x.size(-1))
    output_shape = (int(num_targets), width)
    if edge_index.numel() == 0:
        return source_x.new_zeros((int(num_targets), width * 3))

    source, target = edge_index.long()
    messages = source_x.index_select(0, source)
    counts = source_x.new_zeros(int(num_targets))
    counts.index_add_(0, target, source_x.new_ones(target.numel()))
    denominator = counts.clamp_min(1.0).unsqueeze(-1)

    summed = source_x.new_zeros(output_shape)
    summed.index_add_(0, target, messages)
    mean = summed / denominator

    squared = source_x.new_zeros(output_shape)
    squared.index_add_(0, target, messages.square())
    variance = (squared / denominator - mean.square()).clamp_min(0.0)
    # Singleton neighborhoods need a finite sqrt derivative.
    standard_deviation = (variance + 1e-6).sqrt()
    standard_deviation = torch.where(
        counts.unsqueeze(-1).gt(0),
        standard_deviation,
        torch.zeros_like(standard_deviation),
    )

    maximum = source_x.new_full(output_shape, -torch.inf)
    expanded_target = target.unsqueeze(-1).expand(-1, width)
    maximum.scatter_reduce_(
        0,
        expanded_target,
        messages,
        reduce="amax",
        include_self=True,
    )
    maximum = torch.where(counts.unsqueeze(-1).gt(0), maximum, torch.zeros_like(maximum))
    return torch.cat([mean, maximum, standard_deviation], dim=-1)


def _mlp(in_channels: int, out_channels: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_channels, out_channels),
        nn.LayerNorm(out_channels),
        nn.GELU(),
        nn.Dropout(dropout),
        nn.Linear(out_channels, out_channels),
        nn.LayerNorm(out_channels),
        nn.GELU(),
    )


class GroupedBehaviorEncoder(nn.Module):
    """Encode behavior groups as a short token sequence or pooled groups."""

    def __init__(
        self,
        in_channels: int,
        feature_groups: list[list[int]],
        hidden_channels: int,
        heads: int,
        dropout: float,
        use_transformer: bool = True,
    ) -> None:
        super().__init__()
        if not feature_groups or any(not group for group in feature_groups):
            raise ValueError("feature_groups must contain non-empty index lists")
        flattened = sorted(index for group in feature_groups for index in group)
        if flattened != list(range(in_channels)):
            raise ValueError("feature_groups must partition all behavior input columns")
        if hidden_channels % heads:
            raise ValueError("hidden_channels must be divisible by behavior attention heads")

        self.group_names: list[str] = []
        self.encoders = nn.ModuleList()
        for group_index, indexes in enumerate(feature_groups):
            buffer_name = f"group_indexes_{group_index}"
            self.register_buffer(
                buffer_name,
                torch.tensor(indexes, dtype=torch.long),
                persistent=True,
            )
            self.group_names.append(buffer_name)
            self.encoders.append(_mlp(len(indexes), hidden_channels, dropout))

        self.group_embedding = nn.Parameter(
            torch.empty(len(feature_groups), hidden_channels)
        )
        self.use_transformer = bool(use_transformer)
        self.cls_token = nn.Parameter(torch.empty(1, 1, hidden_channels))
        if self.use_transformer:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_channels,
                nhead=heads,
                dim_feedforward=hidden_channels * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.transformer = nn.TransformerEncoder(layer, num_layers=1)
        else:
            self.aggregator = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels * 2, hidden_channels),
            )
        self.output_norm = nn.LayerNorm(hidden_channels)
        nn.init.normal_(self.group_embedding, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)

    def forward(self, x: Tensor) -> Tensor:
        tokens = []
        for buffer_name, encoder in zip(self.group_names, self.encoders, strict=True):
            indexes = getattr(self, buffer_name)
            tokens.append(encoder(x.index_select(-1, indexes)))
        grouped = torch.stack(tokens, dim=1) + self.group_embedding.unsqueeze(0)
        if not self.use_transformer:
            return self.output_norm(self.aggregator(grouped.mean(dim=1)))
        cls = self.cls_token.expand(x.size(0), -1, -1)
        encoded = self.transformer(torch.cat([cls, grouped], dim=1))
        return self.output_norm(encoded[:, 0])


class TransactionRelationBlock(nn.Module):
    """One address -> transaction -> address role-aware propagation block."""

    def __init__(
        self,
        hidden_channels: int,
        transaction_channels: int,
        dropout: float,
        role_aware: bool = True,
        ego_residual: bool = False,
    ) -> None:
        super().__init__()
        self.role_aware = bool(role_aware)
        self.ego_residual = bool(ego_residual)
        self.transaction_projection = _mlp(
            transaction_channels, hidden_channels, dropout
        )
        transaction_input = hidden_channels * 4
        self.input_transaction = _mlp(transaction_input, hidden_channels, dropout)
        self.output_transaction = (
            _mlp(transaction_input, hidden_channels, dropout)
            if self.role_aware
            else None
        )
        address_input = hidden_channels * (6 if self.role_aware else 3)
        self.address_update = _mlp(address_input, hidden_channels, dropout)

    @staticmethod
    def _edge(
        edge_index_dict: dict[EdgeType, Tensor],
        edge_type: EdgeType,
        device: torch.device,
    ) -> Tensor:
        value = edge_index_dict.get(edge_type)
        if value is None:
            return torch.empty((2, 0), dtype=torch.long, device=device)
        return value

    def forward(
        self,
        address_state: Tensor,
        transaction_x: Tensor,
        edge_index_dict: dict[EdgeType, Tensor],
    ) -> Tensor:
        device = address_state.device
        transaction_base = self.transaction_projection(transaction_x)
        if not self.role_aware:
            # Preserve cross-side counterparty flow while sharing one role transform.
            # This prevents the target address from re-entering its own one-block
            # representation through the transaction node.
            input_stats = _aggregate_stats(
                address_state,
                self._edge(edge_index_dict, INPUT_EDGE, device),
                transaction_x.size(0),
            )
            output_stats = _aggregate_stats(
                address_state,
                self._edge(edge_index_dict, OUTPUT_REVERSE_EDGE, device),
                transaction_x.size(0),
            )
            input_transaction = self.input_transaction(
                torch.cat([transaction_base, input_stats], dim=-1)
            )
            output_transaction = self.input_transaction(
                torch.cat([transaction_base, output_stats], dim=-1)
            )

            output_edges = self._edge(edge_index_dict, OUTPUT_EDGE, device)
            input_edges = self._edge(edge_index_dict, INPUT_REVERSE_EDGE, device)
            if input_edges.numel():
                input_edges = input_edges.clone()
                input_edges[0] += transaction_x.size(0)
            counterparty_transactions = torch.cat(
                [input_transaction, output_transaction], dim=0
            )
            transaction_to_address = torch.cat(
                [output_edges, input_edges], dim=1
            )
            counterparties = _aggregate_stats(
                counterparty_transactions,
                transaction_to_address,
                address_state.size(0),
            )
            return self.address_update(counterparties)

        input_stats = _aggregate_stats(
            address_state,
            self._edge(edge_index_dict, INPUT_EDGE, device),
            transaction_x.size(0),
        )
        output_stats = _aggregate_stats(
            address_state,
            self._edge(edge_index_dict, OUTPUT_REVERSE_EDGE, device),
            transaction_x.size(0),
        )
        input_transaction = self.input_transaction(
            torch.cat([transaction_base, input_stats], dim=-1)
        )
        if self.output_transaction is None:
            raise RuntimeError("Role-aware transaction encoder is not initialized")
        output_transaction = self.output_transaction(
            torch.cat([transaction_base, output_stats], dim=-1)
        )

        incoming = _aggregate_stats(
            input_transaction,
            self._edge(edge_index_dict, OUTPUT_EDGE, device),
            address_state.size(0),
        )
        outgoing = _aggregate_stats(
            output_transaction,
            self._edge(edge_index_dict, INPUT_REVERSE_EDGE, device),
            address_state.size(0),
        )
        # No address_state residual here: the branch is counterparty-only.
        state = self.address_update(torch.cat([incoming, outgoing], dim=-1))
        if self.ego_residual:
            # Optional ego residual, used only by the design ablation.
            state = state + address_state
        return state


class AddressProjectionRelationBlock(nn.Module):
    """One directed address-to-address counterparty propagation block."""

    def __init__(self, hidden_channels: int, dropout: float) -> None:
        super().__init__()
        self.address_update = _mlp(hidden_channels * 6, hidden_channels, dropout)

    def forward(
        self,
        address_state: Tensor,
        edge_index_dict: dict[EdgeType, Tensor],
    ) -> Tensor:
        empty = torch.empty((2, 0), dtype=torch.long, device=address_state.device)
        incoming = _aggregate_stats(
            address_state,
            edge_index_dict.get(ADDRESS_EDGE, empty),
            address_state.size(0),
        )
        outgoing = _aggregate_stats(
            address_state,
            edge_index_dict.get(ADDRESS_REVERSE_EDGE, empty),
            address_state.size(0),
        )
        return self.address_update(torch.cat([incoming, outgoing], dim=-1))


class TransactionRelationEncoder(nn.Module):
    def __init__(
        self,
        address_channels: int,
        transaction_channels: int,
        hidden_channels: int,
        num_blocks: int,
        dropout: float,
        relation_mode: str = "transaction",
        role_aware: bool = True,
        ego_residual: bool = False,
    ) -> None:
        super().__init__()
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least one")
        if relation_mode not in {"transaction", "address_projection", "gcn", "gat", "graphsage"}:
            raise ValueError("relation_mode must be transaction, address_projection, gcn, gat, or graphsage")
        self.relation_mode = relation_mode
        self.ego_residual = bool(ego_residual)
        self.address_projection = _mlp(address_channels, hidden_channels, dropout)
        if relation_mode in {"gcn", "gat", "graphsage"}:
            self.graph_conv = nn.ModuleList()
            self.graph_norms = nn.ModuleList()
            for _ in range(num_blocks):
                if relation_mode == "gcn":
                    conv = GCNConv(hidden_channels, hidden_channels)
                elif relation_mode == "gat":
                    conv = GATConv(hidden_channels, hidden_channels, heads=1)
                else:
                    conv = SAGEConv(hidden_channels, hidden_channels)
                self.graph_conv.append(conv)
                self.graph_norms.append(nn.LayerNorm(hidden_channels))
            self.blocks = nn.ModuleList()
        elif relation_mode == "transaction":
            blocks = [
                TransactionRelationBlock(
                    hidden_channels=hidden_channels,
                    transaction_channels=transaction_channels,
                    dropout=dropout,
                    role_aware=role_aware,
                    ego_residual=ego_residual,
                )
                for _ in range(num_blocks)
            ]
        elif relation_mode == "address_projection":
            blocks = [
                AddressProjectionRelationBlock(
                    hidden_channels=hidden_channels,
                    dropout=dropout,
                )
                for _ in range(num_blocks)
            ]
        if relation_mode not in {"gcn", "gat", "graphsage"}:
            self.blocks = nn.ModuleList(blocks)

    def forward(
        self,
        address_x: Tensor,
        transaction_x: Tensor,
        edge_index_dict: dict[EdgeType, Tensor],
    ) -> tuple[Tensor, Tensor]:
        state = self.address_projection(address_x)
        if self.relation_mode in {"gcn", "gat", "graphsage"}:
            local: Tensor | None = None
            forward_edges = edge_index_dict.get(ADDRESS_EDGE, torch.empty((2, 0), dtype=torch.long, device=state.device))
            reverse_edges = edge_index_dict.get(ADDRESS_REVERSE_EDGE, torch.empty((2, 0), dtype=torch.long, device=state.device))
            edge_index = torch.cat([forward_edges, reverse_edges], dim=1)
            for conv, norm in zip(self.graph_conv, self.graph_norms, strict=True):
                state = conv(state, edge_index)
                state = torch.nn.functional.gelu(norm(state))
                if local is None:
                    local = state
            if local is None:
                raise RuntimeError("Graph relation encoder has no blocks")
            return local, state
        local = None
        for block in self.blocks:
            if self.relation_mode == "transaction":
                state = block(state, transaction_x, edge_index_dict)
            else:
                state = block(state, edge_index_dict)
            if local is None:
                local = state
        if local is None:
            raise RuntimeError("Relation encoder has no blocks")
        return local, state


class BTRMVCL(nn.Module):
    """Behavior--transaction relation classifier with auxiliary graph views.

    The historical class name is retained for checkpoint compatibility. The
    manuscript-facing model name is BTR-DHGNN.
    """

    def __init__(
        self,
        behavior_channels: int,
        relation_channels: int,
        transaction_channels: int,
        feature_groups: list[list[int]],
        hidden_channels: int = 128,
        projection_channels: int = 64,
        behavior_heads: int = 4,
        relation_blocks: int = 2,
        relation_dropout: float = 0.15,
        dropout: float = 0.3,
        out_channels: int = 2,
        task_mode: str = "full",
        relation_mode: str = "transaction",
        role_aware: bool = True,
        ego_residual: bool = False,
        use_transformer: bool = True,
        use_stability: bool = True,
        gate_stability_mode: str = "predicted",
        fusion_mode: str = "dynamic_gate",
        use_cross_head: bool = True,
        **_: Any,
    ) -> None:
        super().__init__()
        if not 0.0 <= relation_dropout < 1.0:
            raise ValueError("relation_dropout must satisfy 0 <= p < 1")
        if task_mode not in {"full", "behavior_only", "relation_only"}:
            raise ValueError("task_mode must be full, behavior_only or relation_only")
        if fusion_mode not in {"dynamic_gate", "concat", "fixed_average"}:
            raise ValueError("fusion_mode must be dynamic_gate, concat or fixed_average")
        if gate_stability_mode not in {"predicted", "constant"}:
            raise ValueError("gate_stability_mode must be predicted or constant")
        self.ego_residual = bool(ego_residual)
        self.relation_dropout = float(relation_dropout)
        self.task_mode = task_mode
        self.relation_mode = relation_mode
        self.use_transformer = bool(use_transformer)
        self.use_stability = bool(use_stability)
        self.gate_stability_mode = str(gate_stability_mode)
        self.fusion_mode = fusion_mode
        self.use_cross_head = bool(use_cross_head)
        self.hidden_channels = int(hidden_channels)
        self.projection_channels = int(projection_channels)

        if task_mode == "full":
            self.behavior_encoder = GroupedBehaviorEncoder(
                in_channels=behavior_channels,
                feature_groups=feature_groups,
                hidden_channels=hidden_channels,
                heads=behavior_heads,
                dropout=dropout,
                use_transformer=self.use_transformer,
            )
            self.relation_encoder = TransactionRelationEncoder(
                address_channels=relation_channels,
                transaction_channels=transaction_channels,
                hidden_channels=hidden_channels,
                num_blocks=relation_blocks,
                dropout=dropout,
                relation_mode=relation_mode,
                role_aware=role_aware,
                ego_residual=ego_residual,
            )
            self.behavior_head = nn.Linear(hidden_channels, out_channels)
            self.relation_head = nn.Linear(hidden_channels, out_channels)
            if self.use_cross_head:
                self.cross_head = nn.Sequential(
                    nn.Linear(hidden_channels * 4, hidden_channels),
                    nn.LayerNorm(hidden_channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_channels, out_channels),
                )
            self.behavior_projection = nn.Linear(hidden_channels, projection_channels)
            self.local_projection = nn.Linear(hidden_channels, projection_channels)
            self.global_projection = nn.Linear(hidden_channels, projection_channels)
            if self.use_stability:
                self.stability_predictor = nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels // 2),
                    nn.GELU(),
                    nn.Linear(hidden_channels // 2, 1),
                    nn.Sigmoid(),
                )
            if fusion_mode == "dynamic_gate":
                gate_channels = hidden_channels * 4 + int(self.use_stability)
                self.gate = nn.Sequential(
                    nn.Linear(gate_channels, hidden_channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_channels, 2),
                )
            elif fusion_mode == "concat":
                self.concat_head = nn.Sequential(
                    nn.Linear(hidden_channels * 2, hidden_channels),
                    nn.LayerNorm(hidden_channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_channels, out_channels),
                )
            if self.use_cross_head:
                # Preserve the default construction order of the archived run.
                self.cross_weight_logit = nn.Parameter(torch.tensor(-1.1))
        elif task_mode == "behavior_only":
            self.behavior_encoder = GroupedBehaviorEncoder(
                in_channels=behavior_channels,
                feature_groups=feature_groups,
                hidden_channels=hidden_channels,
                heads=behavior_heads,
                dropout=dropout,
                use_transformer=self.use_transformer,
            )
            self.behavior_head = nn.Linear(hidden_channels, out_channels)
        else:
            self.relation_encoder = TransactionRelationEncoder(
                address_channels=relation_channels,
                transaction_channels=transaction_channels,
                hidden_channels=hidden_channels,
                num_blocks=relation_blocks,
                dropout=dropout,
                relation_mode=relation_mode,
                role_aware=role_aware,
                ego_residual=ego_residual,
            )
            self.relation_head = nn.Linear(hidden_channels, out_channels)
            self.local_projection = nn.Linear(hidden_channels, projection_channels)
            self.global_projection = nn.Linear(hidden_channels, projection_channels)
            if self.use_stability:
                self.stability_predictor = nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels // 2),
                    nn.GELU(),
                    nn.Linear(hidden_channels // 2, 1),
                    nn.Sigmoid(),
                )

    def _drop_edges(
        self,
        edge_index_dict: dict[EdgeType, Tensor],
    ) -> dict[EdgeType, Tensor]:
        if self.relation_dropout <= 0:
            return edge_index_dict
        output: dict[EdgeType, Tensor] = {}
        for edge_type, edge_index in edge_index_dict.items():
            if edge_index.numel() == 0:
                output[edge_type] = edge_index
                continue
            keep = torch.rand(edge_index.size(1), device=edge_index.device).ge(
                self.relation_dropout
            )
            if not bool(keep.any()):
                keep[torch.randint(edge_index.size(1), (1,), device=edge_index.device)] = True
            output[edge_type] = edge_index[:, keep]
        return output

    def _relation_views(
        self,
        relation_x: Tensor,
        transaction_x: Tensor,
        edge_index_dict: dict[EdgeType, Tensor],
        stochastic_views: bool,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if stochastic_views and self.relation_dropout > 0:
            local_one, global_one = self.relation_encoder(
                relation_x, transaction_x, self._drop_edges(edge_index_dict)
            )
            local_two, global_two = self.relation_encoder(
                relation_x, transaction_x, self._drop_edges(edge_index_dict)
            )
        else:
            local_one, global_one = self.relation_encoder(
                relation_x, transaction_x, edge_index_dict
            )
            local_two, global_two = local_one, global_one
        return local_one, global_one, local_two, global_two

    def forward(
        self,
        behavior_x: Tensor,
        relation_x: Tensor,
        transaction_x: Tensor,
        edge_index_dict: dict[EdgeType, Tensor],
        stochastic_views: bool | None = None,
    ) -> dict[str, Tensor]:
        if stochastic_views is None:
            stochastic_views = self.training
        if self.task_mode == "behavior_only":
            behavior = self.behavior_encoder(behavior_x)
            behavior_logits = self.behavior_head(behavior)
            zeros_hidden = behavior.new_zeros((behavior.size(0), self.hidden_channels))
            zeros_projection = behavior.new_zeros(
                (behavior.size(0), self.projection_channels)
            )
            return {
                "logits": behavior_logits,
                "behavior_logits": behavior_logits,
                "relation_logits": behavior_logits.detach().new_zeros(behavior_logits.shape),
                "gate_weights": behavior.new_tensor([1.0, 0.0]).expand(behavior.size(0), -1),
                "stability_prediction": behavior.new_zeros(behavior.size(0)),
                "stability_target": behavior.new_ones(behavior.size(0)),
                "behavior_projection": zeros_projection,
                "local_projection": zeros_projection,
                "global_projection_one": zeros_projection,
                "global_projection_two": zeros_projection,
                "behavior_embedding": behavior,
                "relation_embedding": zeros_hidden,
            }

        if self.task_mode == "relation_only":
            local_one, global_one, local_two, global_two = self._relation_views(
                relation_x,
                transaction_x,
                edge_index_dict,
                bool(stochastic_views),
            )
            local = 0.5 * (local_one + local_two)
            relation = 0.5 * (global_one + global_two)
            relation_logits = self.relation_head(relation)
            stability_target = (
                nn.functional.cosine_similarity(global_one, global_two, dim=-1) + 1.0
            ) * 0.5
            stability_prediction = (
                self.stability_predictor(relation).squeeze(-1)
                if self.use_stability
                else relation.new_zeros(relation.size(0))
            )
            zeros_hidden = relation.new_zeros((relation.size(0), self.hidden_channels))
            zeros_projection = relation.new_zeros(
                (relation.size(0), self.projection_channels)
            )
            return {
                "logits": relation_logits,
                "behavior_logits": relation_logits.detach().new_zeros(relation_logits.shape),
                "relation_logits": relation_logits,
                "gate_weights": relation.new_tensor([0.0, 1.0]).expand(relation.size(0), -1),
                "stability_prediction": stability_prediction,
                "stability_target": stability_target.detach(),
                "behavior_projection": zeros_projection,
                "local_projection": self.local_projection(local),
                "global_projection_one": self.global_projection(global_one),
                "global_projection_two": self.global_projection(global_two),
                "behavior_embedding": zeros_hidden,
                "relation_embedding": relation,
            }

        behavior = self.behavior_encoder(behavior_x)
        local_one, global_one, local_two, global_two = self._relation_views(
            relation_x,
            transaction_x,
            edge_index_dict,
            bool(stochastic_views),
        )
        local = 0.5 * (local_one + local_two)
        relation = 0.5 * (global_one + global_two)

        stability_target = (
            nn.functional.cosine_similarity(global_one, global_two, dim=-1) + 1.0
        ) * 0.5
        if self.use_stability:
            stability_prediction = self.stability_predictor(relation).squeeze(-1)
        else:
            stability_prediction = relation.new_zeros(relation.size(0))
        interactions = torch.cat(
            [behavior, relation, (behavior - relation).abs(), behavior * relation],
            dim=-1,
        )
        behavior_logits = self.behavior_head(behavior)
        relation_logits = self.relation_head(relation)
        if self.fusion_mode == "dynamic_gate":
            gate_stability = stability_prediction
            if self.use_stability and self.gate_stability_mode == "constant":
                # Keep the predictor and gate architecture unchanged while
                # removing node-specific stability from the fusion decision.
                gate_stability = torch.full_like(stability_prediction, 0.5)
            gate_input = (
                torch.cat([interactions, gate_stability.unsqueeze(-1)], dim=-1)
                if self.use_stability
                else interactions
            )
            gate_weights = self.gate(gate_input).softmax(dim=-1)
            logits = (
                gate_weights[:, :1] * behavior_logits
                + gate_weights[:, 1:] * relation_logits
            )
            if self.use_cross_head:
                logits = logits + self.cross_weight_logit.sigmoid() * self.cross_head(
                    interactions
                )
        elif self.fusion_mode == "concat":
            gate_weights = behavior.new_full((behavior.size(0), 2), 0.5)
            logits = self.concat_head(torch.cat([behavior, relation], dim=-1))
        else:
            gate_weights = behavior.new_full((behavior.size(0), 2), 0.5)
            logits = 0.5 * (behavior_logits + relation_logits)
        return {
            "logits": logits,
            "behavior_logits": behavior_logits,
            "relation_logits": relation_logits,
            "gate_weights": gate_weights,
            "stability_prediction": stability_prediction,
            "stability_target": stability_target.detach(),
            "behavior_projection": self.behavior_projection(behavior),
            "local_projection": self.local_projection(local),
            "global_projection_one": self.global_projection(global_one),
            "global_projection_two": self.global_projection(global_two),
            "behavior_embedding": behavior,
            "relation_embedding": relation,
        }
