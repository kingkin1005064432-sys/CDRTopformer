"""CDRTopformer with dual-path memory and unified candidate attention."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .dsqm import DSQMBackbone
from .st_cdrformer import UnifiedCandidateAttention

U_VARIANTS = {'full': ()}
LAG_NEIGHBORS = ('row', 'upstream')


class CDRTopformer(DSQMBackbone):
    def _build_sparse_candidates(self, config, data_feature):
        # Transpose road edges to collect upstream neighbors.
        mode = str(config.get('u_lag_neighbors', 'row'))
        if mode not in LAG_NEIGHBORS:
            raise ValueError('u_lag_neighbors must be row or upstream')
        if mode == 'upstream':
            import numpy as np
            transposed = dict(data_feature)
            transposed['adj_mx'] = np.ascontiguousarray(np.asarray(data_feature['adj_mx']).T)
            return super()._build_sparse_candidates(config, transposed)
        return super()._build_sparse_candidates(config, data_feature)

    def __init__(self, config, data_feature):
        variant = str(config.get('u_variant', 'full'))
        if variant not in U_VARIANTS:
            raise ValueError('invalid u_variant')
        parent = {key: config[key] for key in config}
        parent['d_variant'] = 'full'
        super().__init__(parent, data_feature)
        old = self.attn_layers_t[0]
        heads, ff, dropout = old.attn.num_heads, old.feed_forward[0].out_features, old.dropout1.p
        bridge = self.cdr_bridge
        layers = int(config.get('u_num_layers', len(self.attn_layers_t)))
        if layers < 1:
            raise ValueError('u_num_layers must be positive')
        self.unified_layers = nn.ModuleList([
            UnifiedCandidateAttention(
                self.model_dim, heads, ff, dropout, self.in_steps, bridge.candidate_index, bridge.candidate_mask,
                bridge.candidate_type, bridge.candidate_dtw_similarity, U_VARIANTS[variant],
                group_balance=bool(config.get('u_group_balance', True)),
                temporal_offset_bias=bool(config.get('u_temporal_offset_bias', True)))
            for _ in range(layers)])
        init = str(config.get('u_init', 'balanced'))
        if init == 'factorized':
            if layers < 2:
                raise ValueError('factorized initialisation needs at least two layers')
            strength = float(config.get('u_init_strength', 3.0))
            for index, layer in enumerate(self.unified_layers):
                layer.prefer('temporal' if index < layers // 2 else 'spatial', strength)
        elif init != 'balanced':
            raise ValueError('u_init must be balanced or factorized')
        self.u_init = init
        self.attn_layers_t = nn.ModuleList()
        self.attn_layers_s = nn.ModuleList()
        self.cdr_bridge = None
        if self.gpa_moe.num_heads != heads:
            raise ValueError('spatial prior heads must equal unified heads')
        self.u_variant = variant
        checkpointing = config.get('u_checkpoint', 'auto')
        if checkpointing not in (True, False, 'auto'):
            raise ValueError('u_checkpoint must be true, false or auto')
        self.u_checkpoint = (self.num_nodes >= 500) if checkpointing == 'auto' else bool(checkpointing)
        self.d_variant = 'unified_' + variant

    def _spatial_prior(self):
        if self.gpa_moe is None:
            return None
        bias = self.gpa_moe(1)                                   # [H*1, 1, N, N], head-major
        return bias.reshape(bias.shape[0], self.num_nodes, self.num_nodes)

    def forward(self, x, long_history=None, memory_features=None, memory_component=None,
                record_diagnostics=True, enable_cdr=True, return_states=False):
        if long_history is not None:
            if long_history.ndim != 4 or long_history.shape[1:] != (self.history_length, self.num_nodes, 1):
                raise ValueError('D X_long shape differs from the declared protocol')
            if x.shape[:3] != (long_history.shape[0], self.in_steps, self.num_nodes):
                raise ValueError('D X/X_long batch, short-window or node mismatch')
            if not torch.allclose(long_history[:, -self.in_steps:, :, 0], x[..., 0], rtol=1e-5, atol=1e-5):
                raise ValueError('D final history patch must equal the observed short window')
        hidden = self._topformer_hidden(x)
        hidden = self._inject_memory(hidden, long_history, memory_features, memory_component, record_diagnostics)
        state = hidden
        prior = self._spatial_prior()
        record = bool(record_diagnostics) and not self.training
        extra = () if enable_cdr else ('delayed',)
        for layer in self.unified_layers:
            layer.record_mass = record
            if self.u_checkpoint and self.training and torch.is_grad_enabled():
                hidden = checkpoint(layer, hidden, prior, extra, use_reentrant=False)
            else:
                hidden = layer(hidden, prior, extra)
        batch_size = hidden.shape[0]
        if self.use_mixed_proj:
            output = hidden.transpose(1, 2).reshape(batch_size, self.num_nodes, self.in_steps * self.model_dim)
            output = self.output_proj(output).view(batch_size, self.num_nodes, self.out_steps, self.output_dim)
            output = output.transpose(1, 2)
        else:
            output = self.temporal_proj(hidden.transpose(1, 3))
            output = self.output_proj(output.transpose(1, 3))
        if return_states:
            return output, {'state_hidden': state, 'relation_hidden': hidden}
        return output

    def get_gpa_diagnostics(self, full=False):
        if self.gpa_moe is None:
            return {'gpa_disabled': True, 'reason': 'spatial prior unavailable'}
        return super().get_gpa_diagnostics(full=full)

    def get_cdr_diagnostics(self):
        values = super().get_cdr_diagnostics()
        layer = self.unified_layers[0]
        per_node = layer.d_valid.sum(1).float()
        values.update(u_schema='unified_candidate_attention_v1',
                      cdr_bridge='removed: delayed candidates are scored inside every unified layer',
                      u_delayed_candidates_mean=float(per_node.mean()), u_delayed_candidates_min=int(per_node.min()),
                      u_delayed_candidates_max=int(per_node.max()), u_masked_directions=list(layer.masked_directions),
                      u_checkpoint=self.u_checkpoint)
        return values

    def get_memory_diagnostics(self):
        values = super().get_memory_diagnostics()
        values.update(u_variant=self.u_variant, u_num_layers=len(self.unified_layers), u_init=self.u_init,
                      u_relation_parameters=sum(p.numel() for p in self.unified_layers.parameters()))
        for index, layer in enumerate(self.unified_layers):
            for name, mass in layer.last_direction_mass.items():
                values['u_layer%d_mass_%s' % (index, name)] = None if mass is None else float(mass)
        return values
