"""Frozen temporal and spatial memory with state-conditioned retrieval."""

from __future__ import annotations

import math

import torch
from torch import nn

from .candidate_base import CandidateBackbone


class DefaultRetrievalReadout(nn.Module):
    """Read patch tokens of shape [B, N, P, D]."""

    def __init__(self, model_dim, memory_dim, query_dim=32,
                 retrieval_weight=0.05, temperature=1.0):
        super().__init__()
        if not 0.0 < retrieval_weight < 1.0:
            raise ValueError("initial retrieval weight must be strictly in (0,1)")
        if query_dim <= 0 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("query_dim and temperature must be positive")
        self.query_norm = nn.LayerNorm(model_dim)
        self.key_norm = nn.LayerNorm(memory_dim)
        self.query = nn.Linear(model_dim, query_dim, bias=False)
        self.key = nn.Linear(memory_dim, query_dim, bias=False)
        self.mix_logit = nn.Parameter(torch.tensor(
            math.log(retrieval_weight / (1.0 - retrieval_weight))))
        self.temperature = float(temperature)
        self.query_dim = int(query_dim)
        self.last_diagnostics = {}

    def forward(self, tokens, short_hidden, record_diagnostics=True,
                default_only=False):
        if tokens.ndim != 4 or tokens.shape[2] < 2:
            raise ValueError("retrieval requires full [B,N,P,D] memory with P>=2")
        if short_hidden.ndim != 4 or (
            short_hidden.shape[0], short_hidden.shape[2]
        ) != tokens.shape[:2]:
            raise ValueError("short context and memory batch/node dimensions differ")
        anchor = tokens[:, :, -1, :]
        if default_only:
            return anchor
        # The last token has its own default path, so exclude it from retrieval.
        candidates = tokens[:, :, :-1, :]
        query = self.query(self.query_norm(short_hidden.mean(dim=1)))
        keys = self.key(self.key_norm(candidates))
        scores = (query.unsqueeze(2) * keys).sum(-1)
        weights = torch.softmax(scores / (math.sqrt(self.query_dim) * self.temperature), dim=-1)
        retrieved = (weights.unsqueeze(-1) * candidates).sum(dim=2)
        mix = torch.sigmoid(self.mix_logit)
        output = (1.0 - mix) * anchor + mix * retrieved
        if record_diagnostics:
            with torch.no_grad():
                age = torch.arange(candidates.shape[2], 0, -1,
                                   device=tokens.device, dtype=weights.dtype)
                self.last_diagnostics = {
                    "retrieval_weight": float(mix.detach().cpu()),
                    "default_weight": float((1.0 - mix.detach()).cpu()),
                    "candidate_count": int(candidates.shape[2]),
                    "attention_entropy": float((-(weights * weights.clamp_min(1e-12).log()).sum(-1)).mean().cpu()),
                    "attention_max_mass": float(weights.max(-1).values.mean().cpu()),
                    "retrieved_age_patches": float((weights * age).sum(-1).mean().cpu()),
                    "retrieved_minus_default_norm": float((retrieved - anchor).norm(dim=-1).mean().cpu()),
                    "admitted_delta_norm": float((output - anchor).norm(dim=-1).mean().cpu()),
                }
        return output


class DSQMBackbone(CandidateBackbone):
    """Blend retrieved history with the latest patch on each path."""

    _D_VARIANTS = {"full"}

    def __init__(self, config, data_feature):
        variant = str(config.get("d_variant", "full"))
        if variant not in self._D_VARIANTS:
            raise ValueError("expected full model")
        if config.get("baseline_checkpoint_path") or config.get("full_A_checkpoint"):
            raise ValueError("Initialize the predictor without a backbone checkpoint")
        if config.get("freeze_backbone", False):
            raise ValueError("DSQM trains all forecasting parameters in one supervised run")
        if config.get("memory_cache_path") or not config.get("memory_enabled", True):
            raise ValueError("DSQM requires live full-token paired MAE memory")
        if not config.get("require_full_long_history", False):
            raise ValueError("DSQM requires complete observed long history")
        if str(config.get("train_loss", "none")).lower() not in {"none", "masked_mae"}:
            raise ValueError("DSQM uses zero-masked MAE only")
        if float(config.get("cdr_base_aux_loss_weight", 0.0)) != 0.0:
            raise ValueError("DSQM has no auxiliary or relative-error loss")
        self.history_length = int(config.get("long_history_window", 0))
        self.patch_length = int(config.get("mae_patch_size", 12))
        if (self.patch_length <= 0 or self.history_length % self.patch_length
                or self.history_length // self.patch_length < 2):
            raise ValueError("DSQM needs at least two complete historical patches")
        if int(config.get("input_window", 12)) != self.patch_length:
            raise ValueError("D's default patch must align with the short input window")
        self.d_readout_mode = str(config.get("d_readout_mode", "blend"))
        if self.d_readout_mode not in {"blend", "default"}:
            raise ValueError("DSQM readout mode must be blend or default")
        if config.get("formal_run", False):
            if self.history_length * int(config.get("time_intervals", 0)) != 72 * 3600:
                raise ValueError("DSQM requires 72 hours of history")
            if self.d_readout_mode != "blend":
                raise ValueError("DSQM requires blended readout")

        full_config = {key: config[key] for key in config}
        full_config["cdr_enabled"] = True
        full_config["freeze_backbone"] = False
        super().__init__(full_config, data_feature)
        for encoder in (self.temporal_memory, self.spatial_memory):
            if any(parameter.requires_grad for parameter in encoder.parameters()):
                raise RuntimeError("DSQM MAE encoders must remain frozen")
        args = dict(model_dim=self.model_dim, memory_dim=self.temporal_memory.embed_dim,
                    query_dim=int(config.get("d_query_dim", 32)),
                    retrieval_weight=float(config.get("d_retrieval_weight_init", 0.05)),
                    temperature=float(config.get("d_retrieval_temperature", 1.0)))
        self.temporal_readout = DefaultRetrievalReadout(**args)
        self.spatial_readout = DefaultRetrievalReadout(**args)
        self.d_variant = variant

    def _encode_memory(self, long_history):
        if long_history is None or long_history.ndim != 4 or long_history.shape[1:] != (
            self.history_length, self.num_nodes, 1
        ):
            raise ValueError("DSQM long history must match configured [B,L,N,1]")
        temporal, spatial = self.encode_historical_tokens(long_history)
        return torch.cat((temporal, spatial), dim=-1)

    def _resolve_memory_features(self, long_history, memory_features):
        if memory_features is None:
            memory_features = self._encode_memory(long_history)
        expected = (self.num_nodes, self.history_length // self.patch_length,
                    2 * self.temporal_memory.embed_dim)
        if memory_features.ndim != 4 or memory_features.shape[1:] != expected:
            raise ValueError("Expected tokens of shape [B,N,P,2D]")
        return memory_features

    def forward(self, x, long_history=None, memory_features=None,
                memory_component=None, record_diagnostics=True,
                enable_cdr=True, return_states=False):
        if long_history is not None:
            if long_history.ndim != 4 or long_history.shape[1:] != (
                self.history_length, self.num_nodes, 1
            ):
                raise ValueError("DSQM X_long shape differs from the declared protocol")
            if x.shape[:3] != (long_history.shape[0], self.in_steps, self.num_nodes):
                raise ValueError("DSQM X/X_long batch, short-window or node mismatch")
            if not torch.allclose(long_history[:, -self.in_steps:, :, 0], x[..., 0],
                                  rtol=1e-5, atol=1e-5):
                raise ValueError("DSQM final history patch must equal the observed short window")
        return super().forward(x, long_history, memory_features, memory_component,
                               record_diagnostics, enable_cdr, return_states)

    def _inject_memory(self, hidden, long_history=None, memory_features=None,
                       memory_component=None, record_diagnostics=True):
        component = memory_component or self.memory_component
        if component not in self._MEMORY_COMPONENTS:
            raise ValueError("invalid memory component")
        if component == "off":
            return hidden
        features = self._resolve_memory_features(long_history, memory_features)
        width = self.temporal_memory.embed_dim
        zero = torch.zeros_like(features[:, :, -1, :width])
        default_only = self.d_readout_mode == "default"
        temporal = zero
        spatial = zero
        if self.temporal_readout is not None and component in {"both", "temporal_only"}:
            temporal = self.temporal_readout(features[..., :width], hidden,
                                             record_diagnostics, default_only)
        if self.spatial_readout is not None and component in {"both", "spatial_only"}:
            spatial = self.spatial_readout(features[..., width:], hidden,
                                           record_diagnostics, default_only)
        projected = self.memory_projection(torch.cat((temporal, spatial), dim=-1))
        injection = torch.tanh(self.memory_gate) * projected
        if record_diagnostics:
            with torch.no_grad():
                hidden_norm = hidden.detach().norm(dim=-1).mean()
                memory_norm = injection.detach().norm(dim=-1).mean()
                self._last_memory_diagnostics = {
                    "memory_component": component,
                    "hidden_norm": float(hidden_norm.cpu()),
                    "projected_memory_norm": float(projected.detach().norm(dim=-1).mean().cpu()),
                    "memory_norm": float(memory_norm.cpu()),
                    "memory_to_hidden_ratio": float((memory_norm / hidden_norm.clamp_min(1e-12)).cpu()),
                }
        return hidden + injection.unsqueeze(1)

    def get_memory_diagnostics(self):
        values = super().get_memory_diagnostics()
        values.update(d_variant=self.d_variant, d_readout_mode=self.d_readout_mode,
                      memory_patch_count=self.history_length // self.patch_length)
        for axis in ("temporal", "spatial"):
            reader = getattr(self, axis + "_readout")
            values[axis + "_readout_enabled"] = reader is not None
            if reader is not None:
                values.update({axis + "_" + key: value
                               for key, value in reader.last_diagnostics.items()})
                values[axis + "_query_grad_norm"] = self._grad_norm(reader.query.parameters())
                values[axis + "_key_grad_norm"] = self._grad_norm(reader.key.parameters())
                values[axis + "_mix_grad_norm"] = self._grad_norm((reader.mix_logit,))
        return values
