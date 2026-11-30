"""ESM2/CNN + geometry/MLP affinity model. Requires PyTorch only."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence


@dataclass
class ModelConfig:
    esm_dim: int = 1280
    geometry_dim: int = 21
    hidden_dim: int = 256
    # Non-None selects the original two-convolution blocks for old checkpoints.
    cnn_blocks: int | None = None
    attention_heads: int = 4
    downsample_factor: int = 2
    dropout: float = 0.1
    cnn_layers: int = 3
    pair_tokens: int = 0  # 0 preserves the original checkpoint architecture.
    pair_dim: int = 128
    aligned_fusion: bool = False  # Preserve strict loading of historical checkpoints.


def masked(x: Tensor, mask: Tensor) -> Tensor:
    return x.masked_fill(~mask.unsqueeze(-1), 0)


class ResidualCNNBlock(nn.Module):
    def __init__(self, dim, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, 3, padding=1)
        self.conv2 = nn.Conv1d(dim, dim, 3, padding=1)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        residual = masked(x, mask)
        h = self.conv1(residual.transpose(1, 2)).transpose(1, 2)
        h = masked(self.dropout(self.activation(self.norm1(h))), mask)
        h = self.conv2(h.transpose(1, 2)).transpose(1, 2)
        return masked(self.norm2(residual + h), mask)


class ResidualCNNLayer(nn.Module):
    """One length-preserving convolution with a residual connection."""
    def __init__(self, dim, dropout):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, stride=1, padding=1)
        self.norm = nn.LayerNorm(dim)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        residual = masked(x, mask)
        h = self.conv(residual.transpose(1, 2)).transpose(1, 2)
        h = self.dropout(self.activation(h))
        return masked(self.norm(residual + h), mask)


class CrossModalFusion(nn.Module):
    """Simultaneous S<-G and G<-S updates within ONE protein."""
    def __init__(self, dim, heads, dropout, aligned=False):
        super().__init__()
        self.s_from_g = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.g_from_s = nn.MultiheadAttention(dim, heads, dropout, batch_first=True)
        self.s_gate = nn.Linear(2 * dim, dim)
        self.g_gate = nn.Linear(2 * dim, dim)
        self.s_norm = nn.LayerNorm(dim)
        self.g_norm = nn.LayerNorm(dim)
        self.aligned = aligned
        if aligned:
            self.local_s_from_g = nn.Linear(dim, dim, bias=False)
            self.local_g_from_s = nn.Linear(dim, dim, bias=False)

    def forward(self, s, g, seq_mask, structure_mask):
        # Prevent all-masked attention rows when a protein has no structure.
        safe_mask = structure_mask.clone()
        has_structure = safe_mask.any(dim=1)
        safe_mask[~has_structure, 0] = True
        cs, _ = self.s_from_g(s, g, g, key_padding_mask=~safe_mask,
                             need_weights=False)
        cs = cs * has_structure[:, None, None].to(cs.dtype)
        cg, _ = self.g_from_s(g, s, s, key_padding_mask=~seq_mask,
                             need_weights=False)
        if self.aligned:
            # Feature preparation scatters geometry to original sequence positions.
            # Local contexts are valid only where that correspondence exists.
            valid = structure_mask & seq_mask
            cs = cs + masked(self.local_s_from_g(masked(g, valid)), valid)
            cg = cg + masked(self.local_g_from_s(masked(s, valid)), valid)
        s_out = self.s_norm(s + torch.sigmoid(self.s_gate(torch.cat((s, cs), -1))) * cs)
        g_out = self.g_norm(g + torch.sigmoid(self.g_gate(torch.cat((g, cg), -1))) * cg)
        return masked(s_out, seq_mask), masked(g_out, seq_mask)


class MeanGraphSAGE(nn.Module):
    """Standard mean aggregation: W_self*x + W_neighbor*mean(neighbors).

    edge_index[0] is source; edge_index[1] is destination. No edge weights.
    Isolated nodes retain their self transformation. No implicit self edges.
    """
    def __init__(self, dim):
        super().__init__()
        self.self_linear = nn.Linear(dim, dim)
        self.neighbor_linear = nn.Linear(dim, dim, bias=False)

    def forward(self, x, edge_index):
        source, destination = edge_index
        total = torch.zeros_like(x).index_add(0, destination, x[source])
        degree = x.new_zeros(x.shape[0]).index_add(
            0, destination, x.new_ones(source.numel()))
        mean = total / degree.clamp_min(1).unsqueeze(-1)
        return self.self_linear(x) + self.neighbor_linear(mean)


def downsample(x, mask, factor):
    """Non-overlapping masked means; preserves a final partial window."""
    batch, length, dim = x.shape
    extra = (-length) % factor
    if extra:
        x = torch.cat((x, x.new_zeros(batch, extra, dim)), dim=1)
        mask = torch.cat((mask, mask.new_zeros(batch, extra)), dim=1)
    windows = masked(x, mask).reshape(batch, -1, factor, dim)
    counts = mask.reshape(batch, -1, factor).sum(-1)
    result = windows.sum(2) / counts.clamp_min(1).unsqueeze(-1)
    return result, counts.gt(0).sum(-1)


class ProteinEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        d = config.hidden_dim
        if d % 2 or d % config.attention_heads:
            raise ValueError('hidden_dim must be even and divisible by attention_heads')
        if config.downsample_factor < 1 or config.cnn_layers < 1:
            raise ValueError('downsample_factor and cnn_layers must be positive')
        if config.cnn_blocks is not None and config.cnn_blocks < 1:
            raise ValueError('cnn_blocks must be positive when specified')
        self.projection = nn.Conv1d(config.esm_dim, d, 1)
        if config.cnn_blocks is None:
            self.cnn = nn.ModuleList([
                ResidualCNNLayer(d, config.dropout) for _ in range(config.cnn_layers)])
        else:
            self.cnn = nn.ModuleList([
                ResidualCNNBlock(d, config.dropout) for _ in range(config.cnn_blocks)])
        self.geometry_mlp = nn.Sequential(
            nn.Linear(config.geometry_dim, d // 2), nn.GELU(),
            nn.Dropout(config.dropout), nn.Linear(d // 2, d), nn.LayerNorm(d))
        self.fusion = CrossModalFusion(d, config.attention_heads, config.dropout,
                                      aligned=config.aligned_fusion)
        self.bilstm = nn.LSTM(d, d // 2, num_layers=1,
                              bidirectional=True, batch_first=True)
        self.sage1 = MeanGraphSAGE(d)
        self.sage2 = MeanGraphSAGE(d)
        self.graph_activation = nn.GELU()
        self.graph_dropout = nn.Dropout(config.dropout)

    def forward(self, batch, return_nodes=False):
        esm, geometry = batch['esm'], batch['geometry']
        mask = batch['mask']
        structure_mask = batch['structure_mask'] & mask
        # Padding and missing geometry cannot influence valid inputs.
        s = self.projection(masked(esm, mask).transpose(1, 2)).transpose(1, 2)
        s = masked(s, mask)
        for block in self.cnn:
            s = block(s, mask)
        g = masked(self.geometry_mlp(masked(geometry, structure_mask)), structure_mask)
        s, g = self.fusion(s, g, mask, structure_mask)

        sequence, lengths = downsample(s, mask, self.config.downsample_factor)
        packed = pack_padded_sequence(sequence, lengths.cpu(), batch_first=True,
                                      enforce_sorted=False)
        _, (hidden, _) = self.bilstm(packed)
        sequence_vector = torch.cat((hidden[-2], hidden[-1]), dim=-1)

        b, length, d = g.shape
        h = g.reshape(-1, d)
        h = self.graph_dropout(self.graph_activation(self.sage1(h, batch['edge_index'])))
        h = self.graph_activation(self.sage2(h, batch['edge_index']))
        h = masked(h.reshape(b, length, d), mask)
        # Pool all real sequence nodes, including nodes with missing coordinates.
        graph_vector = h.sum(1) / mask.sum(1, keepdim=True)
        if return_nodes:
            return sequence_vector, graph_vector, h
        return sequence_vector, graph_vector


class PairCorrection(nn.Module):
    """Shared latent pooling and symmetric partner-conditioned residual head."""
    def __init__(self, config):
        super().__init__()
        d = config.pair_dim
        if config.pair_tokens < 1 or d % config.attention_heads:
            raise ValueError('Invalid pair token count or dimension')
        self.project = nn.Linear(config.hidden_dim, d)
        self.queries = nn.Parameter(torch.randn(config.pair_tokens, d) * 0.02)
        self.pool = nn.MultiheadAttention(d, config.attention_heads, batch_first=True)
        self.cross = nn.MultiheadAttention(d, config.attention_heads, config.dropout, batch_first=True)
        self.gate = nn.Linear(2*d, d)
        self.norm = nn.LayerNorm(d)
        self.readout = nn.Sequential(nn.Linear(3*d, d), nn.GELU(), nn.Dropout(config.dropout),
                                     nn.Linear(d, 1))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def tokens(self, nodes, mask, return_weights=False):
        nodes = self.project(masked(nodes, mask))
        query = self.queries.unsqueeze(0).expand(nodes.shape[0], -1, -1)
        tokens, weights = self.pool(query, nodes, nodes, key_padding_mask=~mask,
                                    need_weights=return_weights)
        token_mask = torch.arange(query.shape[1], device=mask.device)[None, :] < mask.sum(1)[:, None]
        return masked(tokens, token_mask), token_mask, weights

    def update(self, own, partner, own_mask, partner_mask):
        context, _ = self.cross(own, partner, partner, key_padding_mask=~partner_mask, need_weights=False)
        gate = torch.sigmoid(self.gate(torch.cat((own, context), -1)))
        return masked(self.norm(own + gate * context), own_mask)

    def forward(self, ha, hb, ma, mb):
        a, am, _ = self.tokens(ha, ma)
        b, bm, _ = self.tokens(hb, mb)
        aa = self.update(a, b, am, bm).sum(1) / am.sum(1, keepdim=True)
        bb = self.update(b, a, bm, am).sum(1) / bm.sum(1, keepdim=True)
        return self.readout(torch.cat((aa+bb, (aa-bb).abs(), aa*bb), -1)).squeeze(-1)


class AffinityModel(nn.Module):
    """Shared encoder with optional partner-conditioned correction before pooling."""
    def __init__(self, config=None):
        super().__init__()
        self.config = config or ModelConfig()
        self.encoder = ProteinEncoder(self.config)
        d = self.config.hidden_dim
        self.head = nn.Sequential(
            nn.Linear(6 * d, d), nn.GELU(), nn.Dropout(self.config.dropout),
            nn.Linear(d, 64), nn.GELU(), nn.Linear(64, 1))
        if self.config.pair_tokens:
            self.pair_correction = PairCorrection(self.config)

    def forward(self, protein_a, protein_b):
        if self.config.pair_tokens:
            sa, ga, ha = self.encoder(protein_a, return_nodes=True)
            sb, gb, hb = self.encoder(protein_b, return_nodes=True)
        else:
            sa, ga = self.encoder(protein_a)
            sb, gb = self.encoder(protein_b)
        a, b = torch.cat((sa, ga), -1), torch.cat((sb, gb), -1)
        pair = torch.cat((a + b, (a - b).abs(), a * b), -1)
        result = self.head(pair).squeeze(-1)
        if self.config.pair_tokens:
            result = result + self.pair_correction(ha, hb, protein_a['mask'], protein_b['mask'])
        return result
