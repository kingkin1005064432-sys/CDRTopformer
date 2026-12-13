"""ST-CDRformer attention over the union of temporal, spatial and lag candidates."""
import math
import torch
from torch import nn
import torch.nn.functional as F

REL_SELF, REL_PHYSICAL, REL_DTW, REL_BOTH = 1, 2, 3, 4          # candidate_type codes of the CDR candidate builder
DIRECTIONS = ('temporal', 'spatial', 'delayed')


class _CandidateScores(torch.autograd.Function):
    """Compute query-key scores at indexed positions."""

    @staticmethod
    def forward(ctx, q, k, index):
        ctx.save_for_backward(q, k, index)
        return torch.matmul(q, k.transpose(-1, -2)).gather(-1, index)

    @staticmethod
    def backward(ctx, grad):
        q, k, index = ctx.saved_tensors
        dense = grad.new_zeros(*grad.shape[:-1], k.shape[-2]).scatter_add_(-1, index, grad)
        grad_q = torch.matmul(dense, k) if ctx.needs_input_grad[0] else None
        grad_k = torch.matmul(dense.transpose(-1, -2), q) if ctx.needs_input_grad[1] else None
        return grad_q, grad_k, None


class _CandidateAggregate(torch.autograd.Function):
    """Sum values with sparse attention weights."""

    @staticmethod
    def forward(ctx, a, v, index):
        ctx.save_for_backward(a, v, index)
        return torch.matmul(a.new_zeros(*a.shape[:-1], v.shape[-2]).scatter_add_(-1, index, a), v)

    @staticmethod
    def backward(ctx, grad):
        a, v, index = ctx.saved_tensors
        grad_a = torch.matmul(grad, v.transpose(-1, -2)).gather(-1, index) if ctx.needs_input_grad[0] else None
        grad_v = None
        if ctx.needs_input_grad[1]:
            dense = a.new_zeros(*a.shape[:-1], v.shape[-2]).scatter_add_(-1, index, a)
            grad_v = torch.matmul(dense.transpose(-1, -2), grad)
        return grad_a, grad_v, None


def _check_candidates(candidate_index, candidate_mask, candidate_type):
    """Check that each row starts with its own node and has no duplicates."""
    n, k = candidate_index.shape
    nodes = torch.arange(n).view(n, 1)
    if not bool((candidate_index[:, :1] == nodes).all()) or not bool((candidate_type[:, 0] == REL_SELF).all())\
            or not bool(candidate_mask[:, 0].all()):
        raise ValueError('candidate slot 0 must be the node itself')
    if bool((candidate_index < 0).any()) or bool((candidate_index >= n).any()):
        raise ValueError('candidate index out of range')
    rest, valid = candidate_index[:, 1:], candidate_mask[:, 1:].bool()
    if bool((valid & (rest == nodes)).any()):
        raise ValueError('a non-self candidate slot points to the node itself')
    tagged = torch.where(valid, rest, -1 - torch.arange(k - 1).view(1, -1)).sort(1).values
    if bool(((tagged[:, 1:] == tagged[:, :-1]) & (tagged[:, 1:] >= 0)).any()):
        raise ValueError('duplicate valid candidates in a row')


class UnifiedCandidateAttention(nn.Module):
    def __init__(self, model_dim, num_heads, feed_forward_dim, dropout, num_steps, candidate_index, candidate_mask,
                 candidate_type, candidate_dtw_similarity, masked_directions=(), group_balance=True,
                 temporal_offset_bias=True):
        super().__init__()
        if model_dim % num_heads:
            raise ValueError('model_dim must be divisible by num_heads')
        bad = set(masked_directions) - set(DIRECTIONS)
        if bad:
            raise ValueError('unknown directions %s' % sorted(bad))
        candidate_index, candidate_type = candidate_index.long(), candidate_type.long()
        _check_candidates(candidate_index, candidate_mask, candidate_type)
        steps, nodes = int(num_steps), int(candidate_index.shape[0])
        self.num_heads, self.head_dim, self.num_steps = num_heads, model_dim // num_heads, steps
        self.masked_directions = tuple(sorted(masked_directions))
        self.record_mass = False
        self.last_direction_mass = {}

        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim)
        self.FC_V = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)
        self.feed_forward = nn.Sequential(nn.Linear(model_dim, feed_forward_dim), nn.ReLU(inplace=True),
                                          nn.Linear(feed_forward_dim, model_dim))
        self.ln1 = nn.LayerNorm(model_dim)
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        # Priors (all zero-initialised): temporal relative offset, spatial head offset, delayed source type + DTW.
        self.temporal_bias = nn.Parameter(torch.zeros(num_heads, 2 * steps - 1 if temporal_offset_bias else 1))
        self.spatial_bias = nn.Parameter(torch.zeros(num_heads))
        self.delayed_type_bias = nn.Parameter(torch.zeros(num_heads, 3))
        self.dtw_similarity_scale = nn.Parameter(torch.zeros(num_heads))

        offsets = torch.arange(steps).view(1, steps) - torch.arange(steps).view(steps, 1) + steps - 1
        self.register_buffer('rel_index', offsets if temporal_offset_bias else torch.zeros_like(offsets))
        self.register_buffer('eye_t', torch.eye(steps, dtype=torch.bool))
        self.register_buffer('eye_n', torch.eye(nodes, dtype=torch.bool))
        # Delayed candidates: drop slot 0 (the node itself; (t-1, i) is already a temporal candidate).
        ctype, cmask = candidate_type[:, 1:], candidate_mask[:, 1:].bool()
        valid = cmask & ((ctype == REL_PHYSICAL) | (ctype == REL_DTW) | (ctype == REL_BOTH))
        sub = torch.zeros_like(ctype)
        sub[ctype == REL_DTW], sub[ctype == REL_BOTH] = 1, 2
        self.register_buffer('d_index', candidate_index[:, 1:])
        self.register_buffer('d_valid', valid)
        self.register_buffer('d_sub', sub)
        self.register_buffer('d_sim', candidate_dtw_similarity[:, 1:].to(torch.get_default_dtype()))
        # Correct for candidate group size.
        if group_balance:
            self.offset_temporal = -math.log(steps)
            self.offset_spatial = -math.log(max(nodes - 1, 1))
            offset_delayed = -torch.log(valid.sum(1).clamp_min(1).to(torch.get_default_dtype()))
        else:
            self.offset_temporal = self.offset_spatial = 0.0
            offset_delayed = torch.zeros(nodes)
        self.register_buffer('offset_delayed', offset_delayed)

    def prefer(self, direction, strength):
        """Initialize the layer to favor temporal or spatial candidates."""
        if direction not in ('temporal', 'spatial'):
            raise ValueError('prefer: temporal or spatial')
        with torch.no_grad():
            self.delayed_type_bias.fill_(-strength)
            if direction == 'temporal':
                self.spatial_bias.fill_(-strength)
            else:
                if self.temporal_bias.shape[1] == 1:
                    raise ValueError('spatial preference needs the relative-offset temporal bias')
                self.temporal_bias.fill_(-strength)
                self.temporal_bias[:, self.num_steps - 1] = self.offset_spatial - self.offset_temporal

    def _heads(self, x, proj):
        b, t, n, _ = x.shape
        return proj(x).view(b, t, n, self.num_heads, self.head_dim).permute(0, 3, 1, 2, 4)   # [B,H,T,N,d]

    def attention(self, x, spatial_prior=None, extra_masked=()):
        b, t, n, _ = x.shape
        if t != self.num_steps or n != self.eye_n.shape[0]:
            raise ValueError('unified attention: grid shape differs from construction')
        masked = set(self.masked_directions) | set(extra_masked)
        h, scale, kk = self.num_heads, 1.0 / math.sqrt(self.head_dim), self.d_index.shape[1]
        q, k, v = self._heads(x, self.FC_Q), self._heads(x, self.FC_K), self._heads(x, self.FC_V)
        neg = torch.finfo(q.dtype).min
        blocks = {}
        # temporal [B,H,T,N,T']
        s = torch.einsum('bhtnd,bhsnd->bhtns', q, k).mul_(scale)
        s.add_((self.temporal_bias[:, self.rel_index] + self.offset_temporal).to(q.dtype).view(1, h, t, 1, t))
        if 'temporal' in masked:
            s.masked_fill_(~self.eye_t.view(1, 1, t, 1, t), neg)
        blocks['temporal'] = s
        # spatial [B,H,T,N,N']
        if 'spatial' not in masked:
            s = torch.einsum('bhtnd,bhtmd->bhtnm', q, k).mul_(scale)
            bias = (self.spatial_bias + self.offset_spatial).view(h, 1, 1)
            if spatial_prior is not None:
                bias = bias + spatial_prior
            s.add_(bias.to(q.dtype).unsqueeze(0).unsqueeze(2))
            blocks['spatial'] = s.masked_fill_(self.eye_n.view(1, 1, 1, n, n), neg)
        # delayed [B,H,T-1,N,K] for t >= 1
        if 'delayed' not in masked:
            d_index = self.d_index.view(1, 1, 1, n, kk).expand(b, h, t - 1, n, kk)
            s = _CandidateScores.apply(q[:, :, 1:], k[:, :, :-1], d_index).mul_(scale)
            prior = self.delayed_type_bias[:, self.d_sub] + self.dtw_similarity_scale.view(h, 1, 1) * self.d_sim\
                + self.offset_delayed.view(1, n, 1)
            s.add_(prior.to(q.dtype).unsqueeze(0).unsqueeze(2))
            blocks['delayed'] = s.masked_fill_(~self.d_valid.view(1, 1, 1, n, kk), neg)
        # one softmax over the union, with deferred normalisation
        with torch.no_grad():                                   # any per-row shift gives the same softmax
            row_max = blocks['temporal'].amax(-1)                                            # [B,H,T,N]
            if 'spatial' in blocks:
                row_max = torch.maximum(row_max, blocks['spatial'].amax(-1))
            if 'delayed' in blocks:
                row_max = torch.cat([row_max[:, :, :1],
                                     torch.maximum(row_max[:, :, 1:], blocks['delayed'].amax(-1))], dim=2)
        exp = {}
        for name, blk in blocks.items():
            m = row_max[:, :, 1:] if name == 'delayed' else row_max
            exp[name] = blk.sub_(m.unsqueeze(-1)).exp_()
        mass = {name: e.sum(-1) for name, e in exp.items()}
        if 'delayed' in mass:
            mass['delayed'] = F.pad(mass['delayed'], (0, 0, 1, 0))       # no delayed candidates at t = 0
        z = sum(mass.values())
        out = torch.einsum('bhtns,bhsnd->bhtnd', exp['temporal'], v)
        if 'spatial' in exp:
            out = out + torch.einsum('bhtnm,bhtmd->bhtnd', exp['spatial'], v)
        if 'delayed' in exp:
            out = out + F.pad(_CandidateAggregate.apply(exp['delayed'], v[:, :, :-1], d_index), (0, 0, 0, 0, 1, 0))
        out = out / z.unsqueeze(-1)
        if self.record_mass:
            with torch.no_grad():                               # shares over all T*N rows of the batch; sum to 1
                self_mass = (exp['temporal'] * self.eye_t.view(1, 1, t, 1, t)).sum(-1)
                share = {'self': self_mass, 'temporal': mass['temporal'] - self_mass,
                         'spatial': mass.get('spatial'), 'delayed': mass.get('delayed')}
                self.last_direction_mass = {name: None if value is None else (value / z).mean().detach()
                                            for name, value in share.items()}
        out = out.permute(0, 2, 3, 1, 4).reshape(b, t, n, h * self.head_dim)
        return self.out_proj(out)

    def forward(self, x, spatial_prior=None, extra_masked=()):
        out = self.ln1(x + self.dropout1(self.attention(x, spatial_prior, extra_masked)))
        return self.ln2(out + self.dropout2(self.feed_forward(out)))
