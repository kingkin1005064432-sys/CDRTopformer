"""Sparse candidates for traffic and DTW graphs."""

from __future__ import annotations

import hashlib
import math
import os
from logging import getLogger

import numpy as np
import torch
from torch import nn

from libcity.model import loss
from libcity.model.traffic_speed_prediction.GPASTAEformer import (
    _build_connectivity,
    _to_dense_adj,
)
from libcity.model.traffic_speed_prediction.STDMAE import STDMAETopformer
from libcity.model.traffic_speed_prediction.ssl_topo_enhancement.dtw_artifact import (
    load_train_only_dtw_artifact,
)


RELATION_PAD = 0
RELATION_SELF = 1
RELATION_PHYSICAL = 2
RELATION_DTW = 3
RELATION_BOTH = 4
RELATION_NAMES = {
    RELATION_PAD: "pad",
    RELATION_SELF: "self",
    RELATION_PHYSICAL: "physical",
    RELATION_DTW: "dtw",
    RELATION_BOTH: "both",
}


def _sha256_file(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


class DualRelationSparseSCEBridge(nn.Module):
    """Gather lagged features from graph neighbors."""

    _RELATION_MODES = {"physical", "dtw", "union"}
    _ATTENTION_MODES = {"dynamic", "static"}

    def __init__(
        self,
        model_dim,
        num_nodes,
        candidate_index,
        candidate_mask,
        candidate_type,
        candidate_dtw_similarity,
        *,
        relation_dim=32,
        num_heads=4,
        relation_mode="union",
        attention_mode="dynamic",
        candidate_manifest=None,
    ):
        super().__init__()
        self.model_dim = int(model_dim)
        self.num_nodes = int(num_nodes)
        self.relation_dim = int(relation_dim)
        self.num_heads = int(num_heads)
        self.relation_mode = str(relation_mode)
        self.attention_mode = str(attention_mode)
        if self.relation_mode not in self._RELATION_MODES:
            raise ValueError("cdr_relation_mode must be physical, dtw or union")
        if self.attention_mode not in self._ATTENTION_MODES:
            raise ValueError("cdr_attention_mode must be dynamic or static")
        if self.relation_dim <= 0 or self.relation_dim % self.num_heads:
            raise ValueError("cdr_relation_dim must be positive and divisible by heads")
        if candidate_index.ndim != 2 or candidate_index.shape[0] != self.num_nodes:
            raise ValueError("CDR candidate_index must have shape [N,K]")
        expected = tuple(candidate_index.shape)
        if tuple(candidate_mask.shape) != expected:
            raise ValueError("CDR candidate_mask shape mismatch")
        if tuple(candidate_type.shape) != expected:
            raise ValueError("CDR candidate_type shape mismatch")
        if tuple(candidate_dtw_similarity.shape) != expected:
            raise ValueError("CDR DTW similarity shape mismatch")
        if not bool(candidate_mask[:, 0].all()):
            raise ValueError("every CDR row must contain self fallback in slot zero")

        self.max_candidates = int(candidate_index.shape[1])
        self.head_dim = self.relation_dim // self.num_heads
        self.register_buffer("candidate_index", candidate_index.long())
        self.register_buffer("candidate_mask", candidate_mask.bool())
        self.register_buffer("candidate_type", candidate_type.long())
        self.register_buffer(
            "candidate_dtw_similarity", candidate_dtw_similarity.float()
        )

        self.pre_norm = nn.LayerNorm(self.model_dim)
        if self.attention_mode == "dynamic":
            self.q_proj = nn.Linear(self.model_dim, self.relation_dim, bias=False)
            self.k_proj = nn.Linear(self.model_dim, self.relation_dim, bias=False)
        else:
            self.q_proj = None
            self.k_proj = None
        self.v_proj = nn.Linear(self.model_dim, self.relation_dim, bias=False)
        self.out_proj = nn.Linear(self.relation_dim, self.model_dim, bias=False)

        # self / physical / DTW / intersection can be calibrated per head.
        self.relation_type_bias = nn.Parameter(torch.zeros(self.num_heads, 5))
        self.dtw_similarity_scale = nn.Parameter(torch.zeros(self.num_heads))

        # Start with an identity residual.
        self.residual_weight = nn.Parameter(torch.zeros(()))

        self._candidate_manifest = dict(candidate_manifest or {})
        self._last_diagnostics = {}

    @staticmethod
    def _grad_norm(parameters):
        squared = []
        for parameter in parameters:
            if parameter is not None and parameter.grad is not None:
                squared.append(parameter.grad.detach().float().pow(2).sum())
        if not squared:
            return 0.0
        return float(torch.stack(squared).sum().sqrt().cpu())

    def _static_score(self, batch, lag, dtype, device):
        return torch.zeros(
            batch,
            lag,
            self.num_nodes,
            self.num_heads,
            self.max_candidates,
            dtype=dtype,
            device=device,
        )

    def forward(self, hidden, record_diagnostics=True, return_correction=False):
        if hidden.ndim != 4:
            raise ValueError("CDR hidden must have shape [B,T,N,D]")
        batch, steps, nodes, width = hidden.shape
        if nodes != self.num_nodes or width != self.model_dim:
            raise ValueError("CDR hidden node/model dimensions mismatch")
        if steps < 2:
            raise ValueError("CDR requires at least two input timesteps")

        normalized = self.pre_norm(hidden)
        previous = normalized[:, :-1]
        lag = steps - 1

        if self.attention_mode == "dynamic":
            query = self.q_proj(normalized[:, 1:]).view(
                batch, lag, nodes, self.num_heads, self.head_dim
            )
            key_all = self.k_proj(previous)
            # Gather only the K neighbors per node.
            key = key_all[:, :, self.candidate_index, :].view(
                batch,
                lag,
                nodes,
                self.max_candidates,
                self.num_heads,
                self.head_dim,
            )
            scores = (
                query.unsqueeze(3) * key
            ).sum(dim=-1).permute(0, 1, 2, 4, 3)
            scores = scores / math.sqrt(self.head_dim)
        else:
            scores = self._static_score(
                batch, lag, hidden.dtype, hidden.device
            )

        type_bias = self.relation_type_bias[:, self.candidate_type]
        type_bias = type_bias.permute(1, 0, 2).unsqueeze(0).unsqueeze(0)
        scores = scores + type_bias.to(dtype=scores.dtype)
        scores = scores + (
            self.dtw_similarity_scale.view(1, 1, 1, self.num_heads, 1)
            * self.candidate_dtw_similarity.view(
                1, 1, nodes, 1, self.max_candidates
            ).to(dtype=scores.dtype)
        )
        valid = self.candidate_mask.view(
            1, 1, nodes, 1, self.max_candidates
        )
        scores = scores.masked_fill(~valid, -torch.inf)
        attention = torch.softmax(scores, dim=-1)

        value_all = self.v_proj(previous)
        value = value_all[:, :, self.candidate_index, :].view(
            batch,
            lag,
            nodes,
            self.max_candidates,
            self.num_heads,
            self.head_dim,
        )
        message = (
            attention.permute(0, 1, 2, 4, 3).unsqueeze(-1) * value
        ).sum(dim=3)
        message = message.reshape(batch, lag, nodes, self.relation_dim)
        lagged_correction = self.out_proj(message)
        zero_t0 = torch.zeros_like(hidden[:, :1])
        correction = torch.cat([zero_t0, lagged_correction], dim=1)
        effective_weight = torch.tanh(self.residual_weight)
        output = hidden + effective_weight * correction

        if record_diagnostics:
            with torch.no_grad():
                entropy = -(
                    attention * attention.clamp_min(1e-12).log()
                ).sum(dim=-1)
                hidden_norm = hidden.detach().norm(dim=-1).mean()
                correction_norm = correction.detach().norm(dim=-1).mean()
                admitted_norm = (
                    effective_weight.detach() * correction.detach()
                ).norm(dim=-1).mean()
                stats = {
                    "cdr_effective_residual_weight": float(
                        effective_weight.detach().cpu()
                    ),
                    "cdr_attention_entropy": float(entropy.mean().cpu()),
                    "cdr_hidden_norm": float(hidden_norm.cpu()),
                    "cdr_correction_norm": float(correction_norm.cpu()),
                    "cdr_admitted_correction_norm": float(admitted_norm.cpu()),
                    "cdr_admitted_to_hidden_ratio": float(
                        (admitted_norm / hidden_norm.clamp_min(1e-12)).cpu()
                    ),
                    "cdr_t0_correction_absmax": float(
                        correction[:, 0].abs().max().cpu()
                    ),
                }
                for relation_id, relation_name in RELATION_NAMES.items():
                    if relation_id == RELATION_PAD:
                        continue
                    relation_slots = (
                        self.candidate_type == relation_id
                    ).view(1, 1, nodes, 1, self.max_candidates)
                    stats["cdr_attention_mass_{}".format(relation_name)] = float(
                        (attention * relation_slots).sum(dim=-1).mean().cpu()
                    )
                self._last_diagnostics = stats

        if return_correction:
            return output, correction, attention
        return output

    def diagnostics(self):
        values = dict(self._candidate_manifest)
        values.update(self._last_diagnostics)
        values.update({
            "cdr_schema": "cdr_sparse_bridge_diagnostics_v1",
            "cdr_relation_mode": self.relation_mode,
            "cdr_attention_mode": self.attention_mode,
            "cdr_relation_dim": self.relation_dim,
            "cdr_num_heads": self.num_heads,
            "cdr_max_candidates": self.max_candidates,
            "cdr_residual_weight_grad_norm": self._grad_norm(
                (self.residual_weight,)
            ),
            "cdr_q_grad_norm": self._grad_norm(
                () if self.q_proj is None else self.q_proj.parameters()
            ),
            "cdr_k_grad_norm": self._grad_norm(
                () if self.k_proj is None else self.k_proj.parameters()
            ),
            "cdr_v_grad_norm": self._grad_norm(self.v_proj.parameters()),
            "cdr_out_grad_norm": self._grad_norm(self.out_proj.parameters()),
            "cdr_relation_bias_grad_norm": self._grad_norm(
                (self.relation_type_bias, self.dtw_similarity_scale)
            ),
        })
        return values


class CandidateBackbone(STDMAETopformer):
    """Forecasting backbone with a sparse graph bridge."""

    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        self.cdr_enabled = bool(config.get("cdr_enabled", True))
        self.cdr_base_aux_loss_weight = float(
            config.get("cdr_base_aux_loss_weight", 0.0)
        )
        if self.cdr_base_aux_loss_weight < 0.0:
            raise ValueError("cdr_base_aux_loss_weight must be non-negative")
        if self.cdr_base_aux_loss_weight > 0.0 and not self.cdr_enabled:
            raise ValueError(
                "cdr_base_aux_loss_weight requires cdr_enabled=true"
            )
        self.cdr_relation_mode = str(config.get("cdr_relation_mode", "union"))
        self.cdr_attention_mode = str(config.get("cdr_attention_mode", "dynamic"))
        self.cdr_bridge = None
        self.dtw_artifact_manifest = {
            "status": "not_required",
            "path": "",
            "sha256": "",
        }
        self.candidate_manifest = {}

        if self.cdr_enabled:
            candidates = self._build_sparse_candidates(config, data_feature)
            self.candidate_manifest = candidates.pop("manifest")
            self.cdr_bridge = DualRelationSparseSCEBridge(
                self.model_dim,
                self.num_nodes,
                relation_dim=int(config.get("cdr_relation_dim", 32)),
                num_heads=int(config.get("cdr_num_heads", self.num_heads)),
                relation_mode=self.cdr_relation_mode,
                attention_mode=self.cdr_attention_mode,
                candidate_manifest=self.candidate_manifest,
                **candidates,
            )

        self.freeze_backbone = bool(config.get("freeze_backbone", False))
        self.baseline_checkpoint_manifest = {
            "status": "not_loaded",
            "path": "",
            "sha256": "",
        }
        checkpoint_path = str(config.get("baseline_checkpoint_path", ""))
        if checkpoint_path:
            self.load_baseline_checkpoint(
                checkpoint_path,
                str(config.get("baseline_checkpoint_sha256", "")),
            )
        elif self.freeze_backbone and self.formal_run:
            raise ValueError(
                "Freezing the backbone requires baseline_checkpoint_path"
            )
        if self.freeze_backbone:
            if self.cdr_bridge is None:
                raise ValueError("freeze_backbone requires cdr_enabled=true")
            self.set_backbone_trainable(False)

        getLogger().info(
            "[CandidateBackbone] enabled=%s relation=%s attention=%s "
            "relation_dim=%s max_candidates=%s freeze_backbone=%s "
            "base_aux_loss_weight=%.6f",
            self.cdr_enabled,
            self.cdr_relation_mode,
            self.cdr_attention_mode,
            getattr(self.cdr_bridge, "relation_dim", 0),
            getattr(self.cdr_bridge, "max_candidates", 0),
            self.freeze_backbone,
            self.cdr_base_aux_loss_weight,
        )

    def _build_sparse_candidates(self, config, data_feature):
        relation_mode = self.cdr_relation_mode
        if relation_mode not in DualRelationSparseSCEBridge._RELATION_MODES:
            raise ValueError("cdr_relation_mode must be physical, dtw or union")
        max_candidates = int(config.get("cdr_max_candidates", 32))
        if not 1 < max_candidates <= self.num_nodes:
            raise ValueError("cdr_max_candidates must be in [2,num_nodes]")

        adj = _to_dense_adj(data_feature.get("adj_mx"))
        connectivity = _build_connectivity(
            adj,
            float(config.get("topo_adj_threshold", 0.0)),
            int(config.get("topo_adj_topk", 0)),
        )
        physical_rows = [
            np.flatnonzero(connectivity[row] > 0).astype(np.int64).tolist()
            for row in range(self.num_nodes)
        ]

        dtw_rows = [[] for _ in range(self.num_nodes)]
        dtw_similarity_rows = [{} for _ in range(self.num_nodes)]
        if relation_mode in {"dtw", "union"}:
            expected_k = int(config.get("cdr_dtw_topk", 16))
            artifact = load_train_only_dtw_artifact(
                config.get("cdr_dtw_graph_path", ""),
                expected_dataset=config.get("dataset"),
                expected_nodes=self.num_nodes,
                expected_k=expected_k,
                expected_data_col=config.get("data_col", ["traffic_flow"]),
                expected_input_window=int(config.get("input_window", self.in_steps)),
                expected_output_window=int(config.get("output_window", self.out_steps)),
                expected_train_rate=float(config.get("train_rate", 0.6)),
                expected_backend=config.get("cdr_dtw_backend") or None,
                verify_sha256=bool(config.get("cdr_verify_dtw_sha256", True)),
                verify_source_sha256=bool(
                    config.get("cdr_verify_dtw_source_sha256", False)
                ),
            )
            geo_ids = [str(value) for value in data_feature.get("geo_ids", [])]
            if not geo_ids:
                raise ValueError("CDR DTW contract requires data_feature.geo_ids")
            artifact_geo_ids = artifact["geo_ids"].tolist()
            if geo_ids != artifact_geo_ids:
                raise ValueError("CDR DTW geo_id order differs from dataset order")
            for row in range(self.num_nodes):
                indices = artifact["topk_indices"][row].astype(np.int64).tolist()
                dtw_rows[row] = indices
                dtw_similarity_rows[row] = {
                    int(index): float(artifact["similarity"][row, index])
                    for index in indices
                }
            artifact_path = artifact["artifact_path"]
            self.dtw_artifact_manifest = {
                "status": "loaded_train_only",
                "path": artifact_path,
                "manifest_path": artifact["manifest_path"],
                "sha256": _sha256_file(artifact_path),
                "manifest": artifact["manifest"],
            }

        index = np.zeros((self.num_nodes, max_candidates), dtype=np.int64)
        mask = np.zeros((self.num_nodes, max_candidates), dtype=np.bool_)
        relation_type = np.zeros((self.num_nodes, max_candidates), dtype=np.int64)
        similarity = np.zeros((self.num_nodes, max_candidates), dtype=np.float32)
        counts = []
        relation_counts = {name: 0 for name in RELATION_NAMES.values()}

        for row in range(self.num_nodes):
            physical = physical_rows[row] if relation_mode in {"physical", "union"} else []
            dtw = dtw_rows[row] if relation_mode in {"dtw", "union"} else []
            if len(physical) > max_candidates - 1:
                raise ValueError(
                    "node {} has {} physical neighbors but cdr_max_candidates={} "
                    "must preserve all physical one-hop edges".format(
                        row, len(physical), max_candidates
                    )
                )
            ordered = [row]
            ordered.extend(node for node in physical if node != row)
            for node in dtw:
                if node != row and node not in ordered and len(ordered) < max_candidates:
                    ordered.append(node)
            physical_set = set(physical)
            dtw_set = set(dtw)
            for slot, node in enumerate(ordered):
                index[row, slot] = node
                mask[row, slot] = True
                if node == row:
                    kind = RELATION_SELF
                    similarity[row, slot] = 1.0
                elif node in physical_set and node in dtw_set:
                    kind = RELATION_BOTH
                    similarity[row, slot] = dtw_similarity_rows[row].get(node, 0.0)
                elif node in physical_set:
                    kind = RELATION_PHYSICAL
                else:
                    kind = RELATION_DTW
                    similarity[row, slot] = dtw_similarity_rows[row].get(node, 0.0)
                relation_type[row, slot] = kind
                relation_counts[RELATION_NAMES[kind]] += 1
            counts.append(len(ordered))
            relation_counts["pad"] += max_candidates - len(ordered)

        manifest = {
            "cdr_candidate_schema": "cdr_sparse_candidates_v1",
            "cdr_candidate_count_min": int(min(counts)),
            "cdr_candidate_count_mean": float(np.mean(counts)),
            "cdr_candidate_count_max": int(max(counts)),
            "cdr_physical_degree_min": int(min(map(len, physical_rows))),
            "cdr_physical_degree_mean": float(np.mean(list(map(len, physical_rows)))),
            "cdr_physical_degree_max": int(max(map(len, physical_rows))),
            "cdr_relation_slot_counts": relation_counts,
            "cdr_runtime_complexity": "O(B*T*N*K); no batch/time N-by-N tensor",
        }
        return {
            "candidate_index": torch.from_numpy(index),
            "candidate_mask": torch.from_numpy(mask),
            "candidate_type": torch.from_numpy(relation_type),
            "candidate_dtw_similarity": torch.from_numpy(similarity),
            "manifest": manifest,
        }

    @staticmethod
    def _extract_state_dict(payload):
        if isinstance(payload, (tuple, list)):
            payload = payload[0]
        if isinstance(payload, dict) and "model_state_dict" in payload:
            payload = payload["model_state_dict"]
        elif isinstance(payload, dict) and "state_dict" in payload:
            payload = payload["state_dict"]
        if not isinstance(payload, dict):
            raise TypeError("baseline checkpoint does not contain a state dict")
        state = {}
        for key, value in payload.items():
            if not torch.is_tensor(value):
                continue
            normalized = key[7:] if key.startswith("module.") else key
            state[normalized] = value
        return state

    def load_baseline_checkpoint(self, path, expected_sha256=""):
        """Load backbone weights without the graph bridge."""
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        actual_sha256 = _sha256_file(path)
        if self.formal_run and not expected_sha256:
            raise ValueError("formal baseline loading requires checkpoint SHA256")
        if expected_sha256 and actual_sha256 != expected_sha256:
            raise ValueError("baseline checkpoint SHA256 mismatch")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        source = self._extract_state_dict(payload)
        target = self.state_dict()
        baseline_keys = {key for key in target if not key.startswith("cdr_bridge.")}
        missing = sorted(baseline_keys - set(source))
        unexpected = sorted(set(source) - baseline_keys)
        mismatched = sorted(
            key for key in baseline_keys & set(source)
            if tuple(source[key].shape) != tuple(target[key].shape)
        )
        if missing or unexpected or mismatched:
            raise ValueError(
                "STDMAETopformer checkpoint contract failed: missing={} "
                "unexpected={} mismatched={}".format(
                    missing, unexpected, mismatched
                )
            )
        for key in baseline_keys:
            target[key] = source[key]
        self.load_state_dict(target, strict=True)
        self.baseline_checkpoint_manifest = {
            "status": "loaded",
            "path": os.path.abspath(path),
            "sha256": actual_sha256,
            "baseline_tensor_count": len(baseline_keys),
        }
        return dict(self.baseline_checkpoint_manifest)

    def train(self, mode=True):
        super().train(mode)
        self._freeze_memory_encoders()
        return self

    def set_backbone_trainable(self, trainable=True):
        """Toggle backbone training while keeping both encoders frozen."""
        for name, parameter in self.named_parameters():
            if name.startswith(("temporal_memory.", "spatial_memory.")):
                parameter.requires_grad_(False)
            elif name.startswith("cdr_bridge."):
                parameter.requires_grad_(True)
            else:
                parameter.requires_grad_(bool(trainable))
        trainable_count = sum(
            parameter.numel() for parameter in self.parameters()
            if parameter.requires_grad
        )
        getLogger().info(
            "[CandidateBackbone] backbone_trainable=%s trainable_parameters=%d",
            bool(trainable), trainable_count,
        )
        return trainable_count

    def branch_parameter_groups(self):
        groups = {"memory_encoders": [], "backbone": [], "cdr_bridge": []}
        for name, parameter in self.named_parameters():
            if name.startswith(("temporal_memory.", "spatial_memory.")):
                groups["memory_encoders"].append((name, parameter))
            elif name.startswith("cdr_bridge."):
                groups["cdr_bridge"].append((name, parameter))
            else:
                groups["backbone"].append((name, parameter))
        return groups

    def forward(
        self,
        x,
        long_history=None,
        memory_features=None,
        memory_component=None,
        record_diagnostics=True,
        enable_cdr=True,
        return_states=False,
    ):
        hidden = self._topformer_hidden(x)
        hidden = self._inject_memory(
            hidden,
            long_history,
            memory_features,
            memory_component,
            record_diagnostics,
        )
        for layer in self.attn_layers_t:
            hidden = layer(hidden, dim=1)
        temporal_hidden = hidden
        if enable_cdr and self.cdr_bridge is not None:
            hidden = self.cdr_bridge(
                hidden, record_diagnostics=record_diagnostics
            )
        cdr_hidden = hidden
        for layer in self.attn_layers_s:
            gpa_bias = self.gpa_moe(hidden.shape[0])
            hidden = layer(hidden, dim=2, attn_bias=gpa_bias)
        spatial_hidden = hidden
        batch_size = hidden.shape[0]
        if self.use_mixed_proj:
            output = hidden.transpose(1, 2).reshape(
                batch_size, self.num_nodes, self.in_steps * self.model_dim
            )
            output = self.output_proj(output).view(
                batch_size, self.num_nodes, self.out_steps, self.output_dim
            )
            output = output.transpose(1, 2)
        else:
            output = self.temporal_proj(hidden.transpose(1, 3))
            output = self.output_proj(output.transpose(1, 3))
        if return_states:
            return output, {
                "temporal_hidden": temporal_hidden,
                "cdr_hidden": cdr_hidden,
                "spatial_hidden": spatial_hidden,
            }
        return output

    def _forward_from_batch(self, batch, **kwargs):
        if "X_memory" in batch.data:
            return self.forward(
                batch["X"], memory_features=batch["X_memory"], **kwargs
            )
        return self.forward(batch["X"], long_history=batch["X_long"], **kwargs)

    def predict(self, batch):
        return self._forward_from_batch(batch)

    def calculate_loss(self, batch):
        truth = self._scaler.inverse_transform(
            batch["y"][..., :self.output_dim]
        )
        prediction = self._scaler.inverse_transform(
            self.predict(batch)[..., :self.output_dim]
        )
        return loss.masked_mae_torch(prediction, truth, null_val=0.0)

    def calculate_base_loss(self, batch):
        """Masked MAE for the backbone prediction."""
        truth = self._scaler.inverse_transform(
            batch["y"][..., :self.output_dim]
        )
        prediction = self._scaler.inverse_transform(
            self._forward_from_batch(
                batch,
                enable_cdr=False,
                record_diagnostics=False,
            )[..., :self.output_dim]
        )
        return loss.masked_mae_torch(prediction, truth, null_val=0.0)

    def prediction_contribution_diagnostics(self, batch):
        memory_features = self.memory_features_from_batch(batch)
        enabled = self.forward(
            batch["X"], memory_features=memory_features, enable_cdr=True,
            record_diagnostics=True,
        )
        disabled = self.forward(
            batch["X"], memory_features=memory_features, enable_cdr=False,
            record_diagnostics=False,
        )
        enabled = self._scaler.inverse_transform(
            enabled[..., :self.output_dim]
        )
        disabled = self._scaler.inverse_transform(
            disabled[..., :self.output_dim]
        )
        return {
            "cdr_prediction_delta_mae": float(
                (enabled - disabled).abs().mean().detach().cpu()
            ),
            "cdr_prediction_delta_absmax": float(
                (enabled - disabled).abs().max().detach().cpu()
            ),
        }

    def get_cdr_diagnostics(self):
        values = {
            "cdr_enabled": self.cdr_enabled,
            "freeze_backbone": self.freeze_backbone,
            "cdr_base_aux_loss_weight": self.cdr_base_aux_loss_weight,
            "baseline_checkpoint": dict(self.baseline_checkpoint_manifest),
        }
        if self.cdr_bridge is not None:
            values.update(self.cdr_bridge.diagnostics())
        return values

    def get_dtw_artifact_manifest(self):
        return dict(self.dtw_artifact_manifest)

    def get_baseline_checkpoint_manifest(self):
        return dict(self.baseline_checkpoint_manifest)
