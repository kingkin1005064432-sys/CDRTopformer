"""Clean-room STD-MAE components for long-context traffic experts.

    The implementation follows the IJCAI 2024 paper and the public repository at
commit ``29fba76216f7ff9f2b51d097786cb5c91a8dae8b``.  That repository does not
publish a license, so no source is copied here.  The forecasting adapter is a
research port: frozen temporal/spatial encoders condition the local LibCity
STAEformer through a small configurable additive memory gate.
"""

from __future__ import annotations

import math
import os
import hashlib
from logging import getLogger

import torch
from torch import nn

from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel
from libcity.model.traffic_speed_prediction.STAEformer import STAEformer
from libcity.model.traffic_speed_prediction.Topformer import Topformer


def _sha256_file(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _axis_encoding(length, width, device, dtype):
    if width % 2:
        raise ValueError("sinusoidal axis width must be even")
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    scale = torch.exp(
        torch.arange(0, width, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / width)
    )
    encoding = torch.zeros(length, width, device=device, dtype=torch.float32)
    encoding[:, 0::2] = torch.sin(position * scale)
    encoding[:, 1::2] = torch.cos(position * scale)
    return encoding.to(dtype=dtype)


def _two_dimensional_encoding(nodes, patches, width, device, dtype):
    if width % 4:
        raise ValueError("STD-MAE embed_dim must be divisible by four")
    half = width // 2
    node_encoding = _axis_encoding(nodes, half, device, dtype)[:, None, :]
    patch_encoding = _axis_encoding(patches, half, device, dtype)[None, :, :]
    return torch.cat(
        [node_encoding.expand(nodes, patches, half),
         patch_encoding.expand(nodes, patches, half)],
        dim=-1,
    )


class STDMAEEncoder(nn.Module):
    """Patch MAE with either temporal-token or spatial-token masking."""

    def __init__(
        self,
        patch_size=12,
        in_channel=1,
        embed_dim=96,
        num_heads=4,
        mlp_ratio=4,
        dropout=0.1,
        mask_ratio=0.25,
        encoder_depth=4,
        decoder_depth=1,
        axis="temporal",
    ):
        super().__init__()
        if axis not in {"temporal", "spatial"}:
            raise ValueError("axis must be 'temporal' or 'spatial'")
        if not 0.0 < float(mask_ratio) < 1.0:
            raise ValueError("mask_ratio must be in (0,1)")
        self.patch_size = int(patch_size)
        self.in_channel = int(in_channel)
        self.embed_dim = int(embed_dim)
        self.mask_ratio = float(mask_ratio)
        self.axis = axis
        self.architecture_metadata = {
            "name": "STDMAEEncoder",
            "patch_size": self.patch_size,
            "in_channel": self.in_channel,
            "embed_dim": self.embed_dim,
            "num_heads": int(num_heads),
            "mlp_ratio": int(mlp_ratio),
            "dropout": float(dropout),
            "mask_ratio": self.mask_ratio,
            "encoder_depth": int(encoder_depth),
            "decoder_depth": int(decoder_depth),
        }
        self.patch_embedding = nn.Conv2d(
            self.in_channel,
            self.embed_dim,
            kernel_size=(self.patch_size, 1),
            stride=(self.patch_size, 1),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=int(num_heads),
            dim_feedforward=self.embed_dim * int(mlp_ratio),
            dropout=float(dropout),
            activation="relu",
            batch_first=False,
        )
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=int(num_heads),
            dim_feedforward=self.embed_dim * int(mlp_ratio),
            dropout=float(dropout),
            activation="relu",
            batch_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, int(encoder_depth))
        self.decoder = nn.TransformerEncoder(decoder_layer, int(decoder_depth))
        self.encoder_norm = nn.LayerNorm(self.embed_dim)
        self.decoder_norm = nn.LayerNorm(self.embed_dim)
        self.encoder_to_decoder = nn.Linear(self.embed_dim, self.embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.output_layer = nn.Linear(self.embed_dim, self.patch_size)

    def _patchify(self, history):
        if history.ndim != 4 or history.shape[-1] != self.in_channel:
            raise ValueError("long history must have shape [B,L,N,1]")
        batch, length, nodes, channels = history.shape
        if length % self.patch_size:
            raise ValueError("long history length must be divisible by patch_size")
        values = history.permute(0, 2, 3, 1).reshape(
            batch * nodes, channels, length, 1
        )
        embedded = self.patch_embedding(values).squeeze(-1)
        patches = embedded.view(batch, nodes, self.embed_dim, -1).transpose(-1, -2)
        position = _two_dimensional_encoding(
            nodes, patches.shape[2], self.embed_dim, patches.device, patches.dtype
        )
        return patches, position.unsqueeze(0).expand(batch, -1, -1, -1)

    @staticmethod
    def _transform(module, values):
        batch, groups, sequence, width = values.shape
        encoded = values.reshape(batch * groups, sequence, width).transpose(0, 1)
        encoded = module(encoded)
        return encoded.transpose(0, 1).reshape(batch, groups, sequence, width)

    def encode_full(self, history):
        patches, position = self._patchify(history)
        patches = patches + position
        if self.axis == "spatial":
            patches = patches.transpose(1, 2)
        encoded = self._transform(self.encoder, patches * math.sqrt(self.embed_dim))
        encoded = self.encoder_norm(encoded)
        if self.axis == "spatial":
            encoded = encoded.transpose(1, 2)
        return encoded

    def reconstruction(self, history):
        patches, position = self._patchify(history)
        patches = patches + position
        raw = history[..., 0].permute(0, 2, 1).reshape(
            history.shape[0], history.shape[2], -1, self.patch_size
        )
        if self.axis == "spatial":
            patches = patches.transpose(1, 2)
            position = position.transpose(1, 2)
            raw = raw.transpose(1, 2)
        sequence = patches.shape[2]
        masked_count = max(1, int(round(sequence * self.mask_ratio)))
        masked_count = min(sequence - 1, masked_count)
        permutation = torch.randperm(sequence, device=history.device)
        masked_index = permutation[:masked_count]
        visible_index = permutation[masked_count:]
        visible = patches[:, :, visible_index, :]
        visible = self._transform(self.encoder, visible * math.sqrt(self.embed_dim))
        visible = self.encoder_norm(visible)
        visible = self.encoder_to_decoder(visible)
        visible = visible + position[:, :, visible_index, :]
        masked = self.mask_token.expand(
            patches.shape[0], patches.shape[1], masked_count, self.embed_dim
        )
        masked = masked + position[:, :, masked_index, :]
        decoder_input = torch.cat([visible, masked], dim=2)
        decoded = self._transform(self.decoder, decoder_input * math.sqrt(self.embed_dim))
        decoded = self.decoder_norm(decoded)
        reconstruction = self.output_layer(decoded[:, :, -masked_count:, :])
        target = raw[:, :, masked_index, :]
        return reconstruction, target

    def forward(self, history, pretrain=False):
        if pretrain:
            return self.reconstruction(history)
        return self.encode_full(history)


class STDMAEPretrain(AbstractTrafficStateModel):
    """LibCity trainable wrapper for one decoupled MAE axis."""

    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        num_nodes = int(data_feature.get("num_nodes", 0))
        if num_nodes <= 0:
            raise ValueError("STD-MAE requires a positive node count")
        self.encoder = STDMAEEncoder(
            patch_size=config.get("mae_patch_size", 12),
            in_channel=1,
            embed_dim=config.get("mae_embed_dim", 96),
            num_heads=config.get("mae_num_heads", 4),
            mlp_ratio=config.get("mae_mlp_ratio", 4),
            dropout=config.get("mae_dropout", 0.1),
            mask_ratio=config.get("mae_mask_ratio", 0.25),
            encoder_depth=config.get("mae_encoder_depth", 4),
            decoder_depth=config.get("mae_decoder_depth", 1),
            axis=config.get("mae_axis", "temporal"),
        )

    def calculate_loss(self, batch):
        reconstruction, target = self.encoder(batch["X_long"], pretrain=True)
        return loss.masked_mae_torch(reconstruction, target, null_val=0.0)

    def predict(self, batch):
        return self.encoder(batch["X_long"], pretrain=False)


def _load_pretrained_encoder(
    encoder,
    checkpoint_path,
    expected_axis,
    *,
    expected_dataset=None,
    expected_history_len=None,
    expected_seed=None,
    require_metadata=False,
):
    if not checkpoint_path:
        raise ValueError("missing {} STD-MAE checkpoint path".format(expected_axis))
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
    if not metadata and isinstance(checkpoint, dict):
        metadata = {
            key: checkpoint.get(key) for key in (
                "dataset", "axis", "history_len", "patch_size", "embed_dim",
                "seed", "architecture",
            ) if key in checkpoint
        }
    expected = {
        "dataset": expected_dataset,
        "axis": expected_axis,
        "history_len": expected_history_len,
        "patch_size": encoder.patch_size,
        "embed_dim": encoder.embed_dim,
        "seed": expected_seed,
        "architecture": encoder.architecture_metadata,
    }
    required = tuple(expected)
    missing = [key for key in required if key not in metadata]
    if require_metadata and missing:
        raise ValueError(
            "{} checkpoint metadata missing: {}".format(
                expected_axis, ", ".join(missing)
            )
        )
    for key, expected_value in expected.items():
        if expected_value is not None and key in metadata:
            if metadata[key] != expected_value:
                raise ValueError(
                    "{} checkpoint {} mismatch: expected {!r}, received {!r}".format(
                        expected_axis, key, expected_value, metadata[key]
                    )
                )
    state = checkpoint.get("model_state_dict", checkpoint)
    prefix = "encoder."
    if "encoder.patch_embedding.weight" in state:
        encoder_state = {
            key[len(prefix):]: value
            for key, value in state.items()
            if key.startswith(prefix)
        }
    else:
        encoder_state = state
    encoder.load_state_dict(encoder_state, strict=True)
    return {
        "status": "pretrained",
        "path": os.path.abspath(checkpoint_path),
        "sha256": _sha256_file(checkpoint_path),
        "metadata": metadata,
    }


class _STDMAEMemoryMixin:
    """Frozen temporal and spatial encoders."""

    _MEMORY_COMPONENTS = {"both", "temporal_only", "spatial_only", "off"}

    def _setup_stdmae_memory(self, config):
        self.memory_enabled = bool(config.get("memory_enabled", True))
        self.formal_run = bool(config.get("formal_run", False))
        allow_uninitialized = bool(config.get("allow_uninitialized_memory", False))
        if self.formal_run and allow_uninitialized:
            raise RuntimeError(
                "formal STD-MAE runs forbid allow_uninitialized_memory=true"
            )
        self.memory_component = str(config.get("memory_component", "both"))
        if self.memory_component not in self._MEMORY_COMPONENTS - {"off"}:
            raise ValueError(
                "memory_component must be both, temporal_only, or spatial_only"
            )
        encoder_args = dict(
            patch_size=config.get("mae_patch_size", 12),
            in_channel=1,
            embed_dim=config.get("mae_embed_dim", 96),
            num_heads=config.get("mae_num_heads", 4),
            mlp_ratio=config.get("mae_mlp_ratio", 4),
            dropout=config.get("mae_dropout", 0.1),
            mask_ratio=config.get("mae_mask_ratio", 0.25),
            encoder_depth=config.get("mae_encoder_depth", 4),
            decoder_depth=config.get("mae_decoder_depth", 1),
        )
        self.temporal_memory = STDMAEEncoder(axis="temporal", **encoder_args)
        self.spatial_memory = STDMAEEncoder(axis="spatial", **encoder_args)
        self.memory_checkpoint_manifest = {}
        if self.memory_enabled and not allow_uninitialized:
            expected = {
                "expected_dataset": config.get("dataset"),
                "expected_history_len": int(config.get("long_history_window", 2016)),
                "expected_seed": int(config.get("seed", 0)),
                "require_metadata": bool(config.get(
                    "require_memory_checkpoint_metadata", self.formal_run
                )),
            }
            self.memory_checkpoint_manifest["temporal"] = _load_pretrained_encoder(
                self.temporal_memory,
                config.get("tmae_checkpoint"),
                "temporal",
                **expected
            )
            self.memory_checkpoint_manifest["spatial"] = _load_pretrained_encoder(
                self.spatial_memory,
                config.get("smae_checkpoint"),
                "spatial",
                **expected
            )
        else:
            status = "disabled" if not self.memory_enabled else "uninitialized_test_only"
            self.memory_checkpoint_manifest = {
                "temporal": {"status": status, "path": "", "sha256": ""},
                "spatial": {"status": status, "path": "", "sha256": ""},
            }
            if allow_uninitialized:
                getLogger().warning(
                    "MEMORY CHECKPOINT STATUS: frozen random encoders (test-only)"
                )
        for encoder in (self.temporal_memory, self.spatial_memory):
            encoder.requires_grad_(False)
            encoder.eval()
        memory_width = 2 * int(config.get("mae_embed_dim", 96))
        self.memory_projection = nn.Linear(memory_width, self.model_dim)
        gate_init = float(config.get("memory_gate_init", 0.0))
        if not -1.0 < gate_init < 1.0:
            raise ValueError("memory_gate_init is an effective tanh value in (-1,1)")
        raw_gate_init = math.atanh(gate_init)
        self.memory_gate = nn.Parameter(
            torch.full((self.model_dim,), raw_gate_init, dtype=torch.float32)
        )
        self.memory_gate_init = gate_init
        self.memory_encoder_micro_batch = int(
            config.get("memory_encoder_micro_batch", 4)
        )
        if self.memory_encoder_micro_batch <= 0:
            raise ValueError("memory_encoder_micro_batch must be positive")
        self._last_memory_diagnostics = {}
        status = ", ".join(
            "{}={} SHA256={}".format(
                axis.upper(), values["status"], values.get("sha256", "")
            ) for axis, values in sorted(self.memory_checkpoint_manifest.items())
        )
        getLogger().info("MEMORY CHECKPOINT STATUS: %s", status)
        getLogger().info(
            "MEMORY ADAPTER: component=%s tanh(gate_init)=%.6f",
            self.memory_component,
            self.memory_gate_init,
        )

    def _freeze_memory_encoders(self):
        self.temporal_memory.eval()
        self.spatial_memory.eval()

    def _encode_memory(self, long_history):
        chunks = []
        with torch.no_grad():
            for history_chunk in torch.split(
                long_history, self.memory_encoder_micro_batch, dim=0
            ):
                temporal = self.temporal_memory(history_chunk)[:, :, -1, :]
                spatial = self.spatial_memory(history_chunk)[:, :, -1, :]
                chunks.append(torch.cat([temporal, spatial], dim=-1))
        return torch.cat(chunks, dim=0)

    def encode_historical_tokens(self, long_history):
        """Return contextualized tokens from both encoders."""
        if long_history is None or long_history.ndim != 4:
            raise ValueError("full history must have shape [B,L,N,1]")
        if long_history.shape[0] == 0 or long_history.shape[2:] != (self.num_nodes, 1):
            raise ValueError("full history batch/node/channel mismatch")
        for encoder in (self.temporal_memory, self.spatial_memory):
            if encoder.training or any(p.requires_grad for p in encoder.parameters()):
                raise RuntimeError("full-token encoding requires frozen eval encoders")
        temporal, spatial = [], []
        with torch.no_grad():
            for chunk in torch.split(long_history, self.memory_encoder_micro_batch, dim=0):
                temporal.append(self.temporal_memory(chunk))
                spatial.append(self.spatial_memory(chunk))
        return torch.cat(temporal, dim=0), torch.cat(spatial, dim=0)

    def _resolve_memory_features(self, long_history, memory_features):
        if memory_features is None:
            if long_history is None:
                raise ValueError(
                    "{} requires X_memory or X_long".format(type(self).__name__)
                )
            memory_features = self._encode_memory(long_history)
        expected_width = (
            self.temporal_memory.embed_dim + self.spatial_memory.embed_dim
        )
        if memory_features.shape[1:] != (self.num_nodes, expected_width):
            raise ValueError("precomputed STD-MAE memory shape mismatch")
        return memory_features

    def _select_memory_component(self, memory_features, component):
        if component not in self._MEMORY_COMPONENTS:
            raise ValueError("unknown memory component {!r}".format(component))
        width = self.temporal_memory.embed_dim
        temporal = memory_features[..., :width]
        spatial = memory_features[..., width:]
        if component == "temporal_only":
            spatial = torch.zeros_like(spatial)
        elif component == "spatial_only":
            temporal = torch.zeros_like(temporal)
        return torch.cat([temporal, spatial], dim=-1)

    def _inject_memory(
        self,
        hidden,
        long_history=None,
        memory_features=None,
        memory_component=None,
        record_diagnostics=True,
    ):
        component = memory_component or self.memory_component
        if not self.memory_enabled or component == "off":
            return hidden
        memory_features = self._resolve_memory_features(
            long_history, memory_features
        )
        selected = self._select_memory_component(memory_features, component)
        projected = self.memory_projection(selected)
        effective_gate = torch.tanh(self.memory_gate)
        injection = effective_gate * projected
        if record_diagnostics:
            with torch.no_grad():
                hidden_norm = hidden.detach().norm(dim=-1).mean()
                projected_norm = projected.detach().norm(dim=-1).mean()
                memory_norm = injection.detach().norm(dim=-1).mean()
                self._last_memory_diagnostics = {
                    "memory_component": component,
                    "hidden_norm": float(hidden_norm.cpu()),
                    "projected_memory_norm": float(projected_norm.cpu()),
                    "memory_norm": float(memory_norm.cpu()),
                    "memory_to_hidden_ratio": float(
                        (memory_norm / hidden_norm.clamp_min(1e-12)).cpu()
                    ),
                }
        return hidden + injection.unsqueeze(1)

    @staticmethod
    def _grad_norm(parameters):
        squared = []
        for parameter in parameters:
            if parameter.grad is not None:
                squared.append(parameter.grad.detach().float().pow(2).sum())
        if not squared:
            return 0.0
        return float(torch.stack(squared).sum().sqrt().cpu())

    def get_memory_diagnostics(self):
        gate = torch.tanh(self.memory_gate.detach())
        values = dict(self._last_memory_diagnostics)
        values.update({
            "memory_gate_mean": float(gate.mean().cpu()),
            "memory_gate_abs_mean": float(gate.abs().mean().cpu()),
            "memory_gate_max_abs": float(gate.abs().max().cpu()),
            "memory_projection_grad_norm": self._grad_norm(
                self.memory_projection.parameters()
            ),
            "memory_gate_grad_norm": self._grad_norm((self.memory_gate,)),
        })
        return values

    def get_memory_checkpoint_manifest(self):
        return self.memory_checkpoint_manifest

    def memory_features_from_batch(self, batch):
        if "X_memory" in batch.data:
            return batch["X_memory"]
        return self._encode_memory(batch["X_long"])

    def predict_memory_component(
        self,
        batch,
        component,
        memory_features=None,
        record_diagnostics=False,
    ):
        if component not in self._MEMORY_COMPONENTS:
            raise ValueError("unknown memory component {!r}".format(component))
        if memory_features is None and component != "off":
            memory_features = self.memory_features_from_batch(batch)
        return self.forward(
            batch["X"],
            memory_features=memory_features,
            memory_component=component,
            record_diagnostics=record_diagnostics,
        )


class STDMAESTAEformer(_STDMAEMemoryMixin, STAEformer):
    """STAEformer conditioned by frozen temporal and spatial STD-MAE memory."""

    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        if self.num_nodes <= 0:
            raise ValueError("STD-MAE STAE gate requires a positive node count")
        self._setup_stdmae_memory(config)

    def train(self, mode=True):
        super().train(mode)
        self._freeze_memory_encoders()
        return self

    def _stae_hidden(self, x):
        batch_size = x.shape[0]
        tod = x[..., -2] if self.add_time_in_day else None
        dow = x[..., -1] if self.add_day_in_week else None
        values = x[..., :self.input_dim]
        features = [self.input_proj(values)]
        if self.add_time_in_day:
            index = (tod * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            features.append(self.tod_embedding(index))
        if self.add_day_in_week:
            features.append(self.dow_embedding(dow.long().clamp(0, 6)))
        if self.spatial_embedding_dim > 0:
            features.append(self.node_emb.expand(batch_size, self.in_steps, -1, -1))
        if self.adaptive_embedding_dim > 0:
            features.append(self.adaptive_embedding.expand(batch_size, -1, -1, -1))
        return torch.cat(features, dim=-1)

    def forward(
        self,
        x,
        long_history=None,
        memory_features=None,
        memory_component=None,
        record_diagnostics=True,
    ):
        hidden = self._stae_hidden(x)
        hidden = self._inject_memory(
            hidden,
            long_history,
            memory_features,
            memory_component,
            record_diagnostics,
        )
        for layer in self.attn_layers_t:
            hidden = layer(hidden, dim=1)
        for layer in self.attn_layers_s:
            hidden = layer(hidden, dim=2)
        batch_size = hidden.shape[0]
        if self.use_mixed_proj:
            output = hidden.transpose(1, 2).reshape(
                batch_size, self.num_nodes, self.in_steps * self.model_dim
            )
            output = self.output_proj(output).view(
                batch_size, self.num_nodes, self.out_steps, self.output_dim
            )
            return output.transpose(1, 2)
        output = self.temporal_proj(hidden.transpose(1, 3))
        return self.output_proj(output.transpose(1, 3))

    def predict(self, batch):
        if "X_memory" in batch.data:
            return self.forward(batch["X"], memory_features=batch["X_memory"])
        return self.forward(batch["X"], long_history=batch["X_long"])

    def calculate_loss(self, batch):
        truth = self._scaler.inverse_transform(batch["y"][..., :self.output_dim])
        prediction = self._scaler.inverse_transform(self.predict(batch)[..., :self.output_dim])
        return loss.masked_mae_torch(prediction, truth, null_val=0.0)


class STDMAETopformer(_STDMAEMemoryMixin, Topformer):
    """Topformer with frozen STD-MAE encoders."""

    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        if self.num_nodes <= 0:
            raise ValueError("STD-MAE Topformer requires a positive node count")
        self._setup_stdmae_memory(config)

    def train(self, mode=True):
        super().train(mode)
        self._freeze_memory_encoders()
        return self

    def _topformer_hidden(self, x):
        batch_size = x.shape[0]
        if self.add_time_in_day:
            tod = x[..., -2]
        if self.add_day_in_week:
            dow = x[..., -1]
        values = x[..., :self.input_dim]
        features = [self.input_proj(values)]
        if self.add_time_in_day:
            index = (tod * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            features.append(self.tod_embedding(index))
        if self.add_day_in_week:
            features.append(self.dow_embedding(dow.long().clamp(0, 6)))
        if self.spatial_embedding_dim > 0:
            features.append(self.node_emb.expand(batch_size, self.in_steps, -1, -1))
        if self.adaptive_embedding_dim > 0:
            features.append(self.adaptive_embedding.expand(batch_size, -1, -1, -1))
        return torch.cat(features, dim=-1)

    def forward(
        self,
        x,
        long_history=None,
        memory_features=None,
        memory_component=None,
        record_diagnostics=True,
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
        for layer in self.attn_layers_s:
            gpa_bias = self.gpa_moe(hidden.shape[0])
            hidden = layer(hidden, dim=2, attn_bias=gpa_bias)
        batch_size = hidden.shape[0]
        if self.use_mixed_proj:
            output = hidden.transpose(1, 2).reshape(
                batch_size, self.num_nodes, self.in_steps * self.model_dim
            )
            output = self.output_proj(output).view(
                batch_size, self.num_nodes, self.out_steps, self.output_dim
            )
            return output.transpose(1, 2)
        output = self.temporal_proj(hidden.transpose(1, 3))
        return self.output_proj(output.transpose(1, 3))

    def predict(self, batch):
        if "X_memory" in batch.data:
            return self.forward(batch["X"], memory_features=batch["X_memory"])
        return self.forward(batch["X"], long_history=batch["X_long"])
