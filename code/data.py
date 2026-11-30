"""Collate unpadded per-protein feature records into model inputs."""
import torch


def collate_proteins(records):
    if not records:
        raise ValueError('Empty batch')
    esm_dim = records[0]['esm'].shape[1]
    geometry_dim = records[0]['geometry'].shape[1]
    lengths = [len(r['esm']) for r in records]
    if min(lengths) < 1:
        raise ValueError('Empty protein sequence')
    width = max(lengths)
    size = len(records)
    esm = torch.zeros(size, width, esm_dim)
    geometry = torch.zeros(size, width, geometry_dim)
    mask = torch.zeros(size, width, dtype=torch.bool)
    structure_mask = torch.zeros_like(mask)
    edges = []
    for i, (record, length) in enumerate(zip(records, lengths)):
        e = torch.as_tensor(record['esm'], dtype=torch.float32)
        g = torch.as_tensor(record['geometry'], dtype=torch.float32)
        sm = torch.as_tensor(record['structure_mask'], dtype=torch.bool)
        edge = torch.as_tensor(record['edge_index'])
        if e.shape != (length, esm_dim) or g.shape != (length, geometry_dim):
            raise ValueError('Inconsistent feature dimensions or residue alignment')
        if sm.shape != (length,):
            raise ValueError('structure_mask must have shape [L]')
        if edge.dtype != torch.long or edge.ndim != 2 or edge.shape[0] != 2:
            raise ValueError('edge_index must be int64 with shape [2, E]')
        if not torch.isfinite(e).all() or not torch.isfinite(g).all():
            raise ValueError('Features must be finite; zero-fill missing values')
        if edge.numel():
            if edge.min() < 0 or edge.max() >= length:
                raise ValueError('Edge endpoint out of range')
            if not sm[edge].all():
                raise ValueError('Spatial edges must reference valid structure nodes')
            if (edge[0] == edge[1]).any():
                raise ValueError('Remove self edges before collation')
            edge = torch.unique(edge, dim=1)
        esm[i, :length], geometry[i, :length] = e, g
        mask[i, :length], structure_mask[i, :length] = True, sm
        # GraphSAGE flattens [B, padded_length, D], so offsets use padded width.
        edges.append(edge + i * width)
    return dict(esm=esm, geometry=geometry, mask=mask,
                structure_mask=structure_mask, edge_index=torch.cat(edges, dim=1))


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}
