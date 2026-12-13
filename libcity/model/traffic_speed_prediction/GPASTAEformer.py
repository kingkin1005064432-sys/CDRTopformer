
import math
from logging import getLogger

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import shortest_path
import torch
import torch.nn as nn

from libcity.model import loss
from libcity.model.abstract_traffic_state_model import AbstractTrafficStateModel





def _to_dense_adj(adj_mx):
    if adj_mx is None:
        raise ValueError("data_feature['adj_mx'] is None. GPASTAEformer requires adjacency matrix.")

    if isinstance(adj_mx, (list, tuple)):
        candidates = []
        for item in adj_mx:
            if sp.issparse(item):
                arr = item.toarray()
            else:
                try:
                    arr = np.asarray(item)
                except Exception:
                    continue
            if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                candidates.append(arr)
        if not candidates:
            raise ValueError("Cannot find square adjacency matrix in adj_mx tuple/list.")
        adj_mx = candidates[-1]

    if sp.issparse(adj_mx):
        adj_mx = adj_mx.toarray()
    adj = np.asarray(adj_mx, dtype=np.float32).copy()
    adj = np.nan_to_num(adj, nan=0.0, posinf=0.0, neginf=0.0)
    np.fill_diagonal(adj, 0.0)
    return adj


def _random_walk(adj):
    rowsum = adj.sum(axis=1)
    inv_rowsum = np.zeros_like(rowsum, dtype=np.float32)
    nonzero = rowsum > 0
    inv_rowsum[nonzero] = 1.0 / rowsum[nonzero]
    return inv_rowsum[:, None] * adj


def _build_connectivity(adj, threshold=0.0, topk=0):
    if topk is not None and topk > 0:
        connectivity = np.zeros_like(adj, dtype=np.float32)
        for i in range(adj.shape[0]):
            row = adj[i]
            valid_idx = np.where(row > threshold)[0]
            if valid_idx.size == 0:
                continue
            k = min(topk, valid_idx.size)
            top_idx = valid_idx[np.argsort(row[valid_idx])[-k:]]
            connectivity[i, top_idx] = 1.0
    else:
        connectivity = (adj > threshold).astype(np.float32)
    np.fill_diagonal(connectivity, 0.0)
    return connectivity


def _compute_spd(adj, max_dist, threshold=0.0, topk=0):
    connectivity = _build_connectivity(adj, threshold, topk)
    dist = shortest_path(connectivity, method="FW", directed=True, unweighted=True)
    dist[np.isinf(dist)] = max_dist
    dist = np.clip(dist, 0, max_dist).astype(np.int64)
    return dist


class TopologicalAttentionBias(nn.Module):
    def __init__(self, spd_matrix, num_heads, max_dist=20, gamma_init=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.max_dist = max_dist
        self.dist_embedding = nn.Embedding(max_dist + 1, num_heads)
        nn.init.normal_(self.dist_embedding.weight, mean=0.0, std=0.02)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))
        self.register_buffer("spd_matrix", torch.LongTensor(spd_matrix))

    def forward(self, batch_size, x=None):
        bias = self.dist_embedding(self.spd_matrix.clamp(max=self.max_dist))
        bias = bias.permute(2, 0, 1) * self.gamma
        bias = bias.unsqueeze(1).expand(self.num_heads, batch_size, *bias.shape[-2:])
        return bias.reshape(self.num_heads * batch_size, 1, *bias.shape[-2:])


class AttentionLayer(nn.Module):
    """Perform attention across the -2 dim (the -1 dim is `model_dim`)."""

    def __init__(self, model_dim, num_heads=8, mask=False):
        super().__init__()

        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask

        self.head_dim = model_dim // num_heads

        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)

        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query, key, value, attn_bias=None):
        batch_size = query.shape[0]
        tgt_length = query.shape[-2]
        src_length = key.shape[-2]

        query = self.FC_Q(query)
        key = self.FC_K(key)
        value = self.FC_V(value)

        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        key = key.transpose(-1, -2)

        attn_score = (query @ key) / self.head_dim ** 0.5

        if attn_bias is not None:
            attn_score = attn_score + attn_bias.to(attn_score.device)

        if self.mask:
            mask = torch.ones(
                tgt_length, src_length, dtype=torch.bool, device=query.device
            ).tril()
            attn_score.masked_fill_(~mask, -torch.inf)

        attn_score = torch.softmax(attn_score, dim=-1)
        out = attn_score @ value
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1)

        out = self.out_proj(out)

        return out


class SelfAttentionLayer(nn.Module):
    def __init__(
            self, model_dim, feed_forward_dim=2048, num_heads=8, dropout=0, mask=False
    ):
        super().__init__()

        self.attn = AttentionLayer(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, dim=-2, attn_bias=None):
        x = x.transpose(dim, -2)
        residual = x
        out = self.attn(x, x, x, attn_bias=attn_bias)
        out = self.dropout1(out)
        out = self.ln1(residual + out)

        residual = out
        out = self.feed_forward(out)
        out = self.dropout2(out)
        out = self.ln2(residual + out)

        out = out.transpose(dim, -2)
        return out




class DiffusionAttentionBias(nn.Module):

    def __init__(self, p_f, p_b, num_heads, diffusion_k=2, diff_bias_norm="none"):
        super().__init__()
        self.num_heads = num_heads
        self.diffusion_k = diffusion_k
        self.diff_bias_norm = diff_bias_norm

        mats = []
        m = np.eye(p_f.shape[0], dtype=np.float32)
        for _ in range(diffusion_k):
            m = m @ p_f
            mats.append(m.copy())
        m = np.eye(p_b.shape[0], dtype=np.float32)
        for _ in range(diffusion_k):
            m = m @ p_b
            mats.append(m.copy())
        
        self.register_buffer("diff_mats", torch.FloatTensor(np.stack(mats, axis=0)))

        self.psi = nn.Parameter(torch.zeros(2 * diffusion_k))   
        self.head_scale = nn.Parameter(torch.ones(num_heads))   # w_h, init 1.0

    def order_weights(self):
        return torch.softmax(self.psi, dim=0)

    def r_diff(self):
        w = self.order_weights()
        r = (w[:, None, None] * self.diff_mats).sum(dim=0)      # [N, N]
        if self.diff_bias_norm == "row_zscore":
            r = (r - r.mean(dim=-1, keepdim=True)) / (r.std(dim=-1, keepdim=True) + 1e-6)
        return r

    def forward(self):
        r = self.r_diff()
        b_diff = self.head_scale[:, None, None] * r.unsqueeze(0)  # [H, N, N]
        return b_diff, r


class TopologicalBiasExpert(nn.Module):

    def __init__(self, spd_matrix, num_heads, max_dist=20):
        super().__init__()
        self.num_heads = num_heads
        self.max_dist = max_dist
        self.dist_embedding = nn.Embedding(max_dist + 1, num_heads)
        nn.init.normal_(self.dist_embedding.weight, mean=0.0, std=0.02)
        self.register_buffer("spd_matrix", torch.LongTensor(spd_matrix))

    def forward(self):
        bias = self.dist_embedding(self.spd_matrix.clamp(max=self.max_dist))
        return bias.permute(2, 0, 1)                              # [H, N, N]


class GraphPriorRouter(nn.Module):

    def __init__(self, num_nodes, router_dim=16, router_hidden_dim=32, num_experts=3):
        super().__init__()
        self.node_emb = nn.Parameter(torch.empty(num_nodes, router_dim))
        nn.init.xavier_uniform_(self.node_emb)
        self.mlp = nn.Sequential(
            nn.Linear(router_dim, router_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(router_hidden_dim, num_experts),
        )

    def forward(self):
        return torch.softmax(self.mlp(self.node_emb), dim=-1)    # [N, 3]


class GraphPriorAttentionMoE(nn.Module):

    EXPERTS = ("diff", "topo", "none")

    def __init__(self, p_f, p_b, spd_matrix, num_heads, num_nodes,
                 expert_mode="moe", diffusion_k=2, max_dist=20,
                 router_dim=16, router_hidden_dim=32,
                 gamma_init=0.0, diff_bias_norm="none", pair_alpha_mode="mean",
                 mix_gamma_diff_init=0.05, mix_gamma_topo_init=0.05):
        super().__init__()
        assert expert_mode in ("moe", "diff_only", "topo_only", "mix")
        assert pair_alpha_mode in ("mean", "query")
        self.expert_mode = expert_mode
        self.pair_alpha_mode = pair_alpha_mode
        self.num_heads = num_heads
        self.num_nodes = num_nodes

        self.diff_expert = DiffusionAttentionBias(
            p_f, p_b, num_heads, diffusion_k, diff_bias_norm
        )
        if expert_mode in ("moe", "topo_only", "mix"):
            self.topo_expert = TopologicalBiasExpert(spd_matrix, num_heads, max_dist)
        if expert_mode == "moe":
            self.router = GraphPriorRouter(num_nodes, router_dim, router_hidden_dim, 3)
        if expert_mode == "mix":
            self.gamma_diff = nn.Parameter(torch.tensor(float(mix_gamma_diff_init)))
            self.gamma_topo = nn.Parameter(torch.tensor(float(mix_gamma_topo_init)))
        else:
            self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def _pair_alpha(self, alpha):
        # alpha: [N, 3] -> [N, N, 3]
        if self.pair_alpha_mode == "mean":
            return 0.5 * (alpha.unsqueeze(1) + alpha.unsqueeze(0))
        
        return alpha.unsqueeze(1).expand(self.num_nodes, self.num_nodes, 3)

    def mixed_bias(self):
        b_diff, _ = self.diff_expert()
        if self.expert_mode == "diff_only":
            return b_diff
        b_topo = self.topo_expert()
        if self.expert_mode == "topo_only":
            return b_topo
        a_pair = self._pair_alpha(self.router())                  # [N, N, 3]
        return (a_pair[..., 0].unsqueeze(0) * b_diff
                + a_pair[..., 1].unsqueeze(0) * b_topo)           

    def forward(self, batch_size):
        if self.expert_mode == "mix":
            b_diff, _ = self.diff_expert()
            b_topo = self.topo_expert()
            bias = self.gamma_diff * b_diff + self.gamma_topo * b_topo
        else:
            bias = self.gamma * self.mixed_bias()                 # [H, N, N]
        bias = bias.unsqueeze(1).expand(self.num_heads, batch_size, *bias.shape[-2:])
        return bias.reshape(self.num_heads * batch_size, 1, *bias.shape[-2:])

    

    @torch.no_grad()
    def diagnostics(self, full=False):
        d = {}
        b_diff, r = self.diff_expert()
        d['expert_mode'] = self.expert_mode
        if self.expert_mode == "mix":
            b_topo = self.topo_expert()
            d['gamma'] = None
            d['gamma_diff'] = float(self.gamma_diff.detach())
            d['gamma_topo'] = float(self.gamma_topo.detach())
            d['abs_gamma_x_mean_abs_bdiff'] = abs(d['gamma_diff']) * float(b_diff.abs().mean())
            d['abs_gamma_topo_x_mean_abs_btopo'] = abs(d['gamma_topo']) * float(b_topo.abs().mean())
        else:
            d['gamma'] = float(self.gamma.detach())
            d['abs_gamma_x_mean_abs_bdiff'] = abs(d['gamma']) * float(b_diff.abs().mean())
        d['psi_softmax'] = self.diff_expert.order_weights().detach().cpu().numpy().tolist()
        d['head_scale'] = self.diff_expert.head_scale.detach().cpu().numpy().tolist()
        if self.expert_mode == "moe":
            alpha = self.router()                                 # [N, 3]
            d['alpha_mean'] = alpha.mean(dim=0).cpu().numpy().tolist()      # [diff, topo, none]
            d['alpha_var'] = alpha.var(dim=0, unbiased=False).cpu().numpy().tolist()
            d['alpha_std'] = alpha.std(dim=0, unbiased=False).cpu().numpy().tolist()
            d['alpha_range'] = (alpha.max(dim=0).values - alpha.min(dim=0).values).cpu().numpy().tolist()
            d['eff_diff'] = abs(d['gamma']) * d['alpha_mean'][0]
            d['eff_topo'] = abs(d['gamma']) * d['alpha_mean'][1]
            if full:
                d['alpha_per_node'] = alpha.cpu().numpy()         # [N, 3]
        if full:
            d['r_diff_stats'] = {
                'mean': float(r.mean()), 'std': float(r.std()),
                'min': float(r.min()), 'max': float(r.max()),
                'nonzero_ratio': float((r != 0).float().mean()),
            }
            if self.expert_mode in ("moe", "topo_only", "mix"):
                b_topo = self.topo_expert()
                d['b_topo_stats_per_head'] = [
                    {'mean': float(b_topo[h].mean()), 'std': float(b_topo[h].std()),
                     'min': float(b_topo[h].min()), 'max': float(b_topo[h].max())}
                    for h in range(self.num_heads)
                ]
            if self.expert_mode in ("moe", "mix"):
                corr = []
                bd = b_diff.reshape(self.num_heads, -1)
                bt = b_topo.reshape(self.num_heads, -1)
                for h in range(self.num_heads):
                    x_ = bd[h] - bd[h].mean()
                    y_ = bt[h] - bt[h].mean()
                    denom = (x_.norm() * y_.norm()).clamp_min(1e-12)
                    corr.append(float((x_ @ y_) / denom))
                d['bias_corr_per_head'] = corr
                d['bias_corr_overall'] = float(np.mean(corr))
        return d




class GPASTAEformer(AbstractTrafficStateModel):

    def __init__(self, config, data_feature):
        super().__init__(config, data_feature)
        self._logger = getLogger()
        self.device = config.get('device', torch.device('cpu'))

        num_nodes = self.data_feature.get('num_nodes')
        self._scaler = self.data_feature.get('scaler')

        in_steps = config.get('input_window', 12)
        out_steps = config.get('output_window', 12)
        steps_per_day = config.get('steps_per_day', 288)
        input_dim = config.get('input_dim', 1)
        output_dim = config.get('output_dim', 1)
        input_embedding_dim = config.get('input_embedding_dim', 24)
        tod_embedding_dim = config.get('tod_embedding_dim', 24)
        dow_embedding_dim = config.get('dow_embedding_dim', 24)
        spatial_embedding_dim = config.get('spatial_embedding_dim', 0)
        adaptive_embedding_dim = config.get('adaptive_embedding_dim', 80)
        feed_forward_dim = config.get('feed_forward_dim', 256)
        num_heads = config.get('num_heads', 4)
        num_layers = config.get('num_layers', 3)
        dropout = config.get('dropout', 0.1)
        use_mixed_proj = config.get('use_mixed_proj', True)

        
        expert_mode = config.get('expert_mode', 'moe')
        diffusion_k = config.get('diffusion_k', 2)
        graph_max_dist = config.get('graph_max_dist', 20)
        router_dim = config.get('router_dim', 16)
        router_hidden_dim = config.get('router_hidden_dim', 32)
        gamma_init = config.get('gamma_init', 0.0)
        mix_gamma_diff_init = config.get('mix_gamma_diff_init', 0.05)
        mix_gamma_topo_init = config.get('mix_gamma_topo_init', 0.05)
        diff_bias_norm = config.get('diff_bias_norm', 'none')
        pair_alpha_mode = config.get('pair_alpha_mode', 'mean')
        self.router_entropy_beta = config.get('router_entropy_beta', 0.0)
        topo_adj_threshold = config.get('topo_adj_threshold', 0.0)
        topo_adj_topk = config.get('topo_adj_topk', 0)

        self.add_time_in_day = config.get("add_time_in_day", False)
        self.add_day_in_week = config.get("add_day_in_week", False)

        self.num_nodes = num_nodes
        self.in_steps = in_steps
        self.out_steps = out_steps
        self.steps_per_day = steps_per_day
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.input_embedding_dim = input_embedding_dim
        self.tod_embedding_dim = tod_embedding_dim
        self.dow_embedding_dim = dow_embedding_dim
        self.spatial_embedding_dim = spatial_embedding_dim
        self.adaptive_embedding_dim = adaptive_embedding_dim
        self.model_dim = input_embedding_dim
        if self.add_time_in_day:
            self.model_dim += tod_embedding_dim
        else:
            self.tod_embedding_dim = 0
        if self.add_day_in_week:
            self.model_dim += dow_embedding_dim
        else:
            self.dow_embedding_dim = 0
        if spatial_embedding_dim > 0:
            self.model_dim += spatial_embedding_dim
        if adaptive_embedding_dim > 0:
            self.model_dim += adaptive_embedding_dim
        if self.model_dim % num_heads != 0:
            raise ValueError(
                "model_dim={} must be divisible by num_heads={}".format(self.model_dim, num_heads)
            )
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.use_mixed_proj = use_mixed_proj

        adj = _to_dense_adj(self.data_feature.get('adj_mx'))
        p_f = _random_walk(adj)
        p_b = _random_walk(adj.T)
        connectivity = _build_connectivity(adj, topo_adj_threshold, topo_adj_topk)
        density = float(connectivity.sum()) / float(connectivity.shape[0] * connectivity.shape[1])
        spd_matrix = _compute_spd(adj, graph_max_dist, topo_adj_threshold, topo_adj_topk)
        unique_spd, counts = np.unique(spd_matrix, return_counts=True)
        self._logger.info("[GPASTAEformer] model_dim = {}".format(self.model_dim))
        self._logger.info("[GPASTAEformer] expert_mode = {}".format(expert_mode))
        self._logger.info("[GPASTAEformer] topo adjacency density = {:.6f}".format(density))
        self._logger.info(
            "[GPASTAEformer] SPD unique = {}".format(
                list(zip(unique_spd.tolist(), counts.tolist()))[:20]
            )
        )

        self.gpa_moe = GraphPriorAttentionMoE(
            p_f, p_b, spd_matrix, num_heads, num_nodes,
            expert_mode=expert_mode, diffusion_k=diffusion_k, max_dist=graph_max_dist,
            router_dim=router_dim, router_hidden_dim=router_hidden_dim,
            gamma_init=gamma_init, diff_bias_norm=diff_bias_norm,
            pair_alpha_mode=pair_alpha_mode,
            mix_gamma_diff_init=mix_gamma_diff_init,
            mix_gamma_topo_init=mix_gamma_topo_init,
        )

        self.input_proj = nn.Linear(input_dim, input_embedding_dim)
        if self.add_time_in_day:
            self.tod_embedding = nn.Embedding(steps_per_day, tod_embedding_dim)
        if self.add_day_in_week:
            self.dow_embedding = nn.Embedding(7, dow_embedding_dim)
        if spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(
                torch.empty(self.num_nodes, self.spatial_embedding_dim)
            )
            nn.init.xavier_uniform_(self.node_emb)
        if adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                nn.Parameter(torch.empty(in_steps, num_nodes, adaptive_embedding_dim))
            )

        if use_mixed_proj:
            self.output_proj = nn.Linear(
                in_steps * self.model_dim, out_steps * output_dim
            )
        else:
            self.temporal_proj = nn.Linear(in_steps, out_steps)
            self.output_proj = nn.Linear(self.model_dim, self.output_dim)

        self.attn_layers_t = nn.ModuleList(
            [
                SelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )

        self.attn_layers_s = nn.ModuleList(
            [
                SelfAttentionLayer(self.model_dim, feed_forward_dim, num_heads, dropout)
                for _ in range(num_layers)
            ]
        )

        gpa_params = sum(p.numel() for p in self.gpa_moe.parameters())
        self._logger.info("[GPASTAEformer] GPA module params = {}".format(gpa_params))

    def forward(self, x):
        batch_size = x.shape[0]

        if self.add_time_in_day:
            tod = x[..., -2]
        if self.add_day_in_week:
            dow = x[..., -1]
        x = x[..., : self.input_dim]

        x = self.input_proj(x)
        features = [x]
        if self.add_time_in_day:
            tod_index = (tod * self.steps_per_day).long().clamp(0, self.steps_per_day - 1)
            tod_emb = self.tod_embedding(tod_index)
            features.append(tod_emb)
        if self.add_day_in_week:
            dow_index = dow.long().clamp(0, 6)
            dow_emb = self.dow_embedding(dow_index)
            features.append(dow_emb)
        if self.spatial_embedding_dim > 0:
            spatial_emb = self.node_emb.expand(
                batch_size, self.in_steps, *self.node_emb.shape
            )
            features.append(spatial_emb)
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(
                size=(batch_size, *self.adaptive_embedding.shape)
            )
            features.append(adp_emb)
        x = torch.cat(features, dim=-1)

        for attn in self.attn_layers_t:
            x = attn(x, dim=1)

        for attn in self.attn_layers_s:
            gpa_bias = self.gpa_moe(batch_size)
            x = attn(x, dim=2, attn_bias=gpa_bias)

        if self.use_mixed_proj:
            out = x.transpose(1, 2)
            out = out.reshape(
                batch_size, self.num_nodes, self.in_steps * self.model_dim
            )
            out = self.output_proj(out).view(
                batch_size, self.num_nodes, self.out_steps, self.output_dim
            )
            out = out.transpose(1, 2)
        else:
            out = x.transpose(1, 3)
            out = self.temporal_proj(out)
            out = self.output_proj(out.transpose(1, 3))

        return out

    def get_gpa_diagnostics(self, full=False):
        return self.gpa_moe.diagnostics(full=full)

    def predict(self, batch):
        return self.forward(batch['X'])

    def calculate_loss(self, batch):
        y_true = batch['y']
        y_predicted = self.predict(batch)
        y_true = self._scaler.inverse_transform(y_true[..., :self.output_dim])
        y_predicted = self._scaler.inverse_transform(y_predicted[..., :self.output_dim])
        pred_loss = loss.masked_mae_torch(y_predicted, y_true, null_val=0.0)
        
        if self.router_entropy_beta > 0 and self.gpa_moe.expert_mode == "moe":
            alpha = self.gpa_moe.router()
            entropy = -(alpha * (alpha + 1e-12).log()).sum(dim=-1).mean()
            pred_loss = pred_loss + self.router_entropy_beta * entropy
        return pred_loss
