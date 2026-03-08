from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch_geometric.nn import TransformerConv


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int, theta: int = 10000) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(self.theta) / max(half_dim - 1, 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None].float() * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class FiLMConditioner(nn.Module):
    def __init__(self, cond_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
        )
        final = self.net[-1]
        assert isinstance(final, nn.Linear)
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)
        with torch.no_grad():
            final.bias[:hidden_dim].fill_(1.0)

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gamma, beta = self.net(cond).chunk(2, dim=-1)
        return gamma, beta


class GraphTransformerBlock(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, cond_dim: int) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim must be divisible by heads: {hidden_dim} vs {heads}")
        self.conv = TransformerConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim // heads,
            heads=heads,
            concat=True,
            beta=False,
            dropout=0.0,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.film = FiLMConditioner(cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.act = nn.SiLU()

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        cond_per_node: torch.Tensor,
        node_mask: torch.Tensor,
    ) -> torch.Tensor:
        residual = h
        h = self.conv(h, edge_index)
        h = self.norm(h + residual)
        gamma, beta = self.film(cond_per_node)
        h = gamma * h + beta
        h = self.act(h)
        return h * node_mask.unsqueeze(-1)


class GraphDiffusionDenoiser(nn.Module):
    def __init__(
        self,
        num_owners: int,
        num_slots: int = 0,
        cond_dim: int = 17,
        xt_dim: int = 13363,
        owner_dim: int = 32,
        slot_dim: int = 32,
        slot_feature_dim: int = 0,
        time_dim: int = 128,
        cond_hidden_dim: int = 128,
        hidden_dim: int = 256,
        heads: int = 4,
        num_layers: int = 4,
        decoder_hidden_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.num_owners = int(num_owners)
        self.num_slots = int(num_slots)
        self.cond_dim = int(cond_dim)
        self.xt_dim = int(xt_dim)
        self.owner_dim = int(owner_dim)
        self.slot_dim = int(slot_dim)
        self.slot_feature_dim = int(slot_feature_dim)
        self.time_dim = int(time_dim)
        self.cond_hidden_dim = int(cond_hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.num_layers = int(num_layers)
        self.decoder_hidden_dim = int(decoder_hidden_dim)

        self.owner_emb = nn.Embedding(self.num_owners, owner_dim) if self.num_owners > 0 and owner_dim > 0 else None
        self.slot_emb = nn.Embedding(self.num_slots, slot_dim) if self.num_slots > 0 and slot_dim > 0 else None
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_dim),
            nn.Linear(time_dim, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        self.cond_mlp = nn.Sequential(
            nn.Linear(cond_dim, 256),
            nn.SiLU(),
            nn.Linear(256, cond_hidden_dim),
        )
        input_dim = xt_dim + 1 + time_dim + cond_hidden_dim + self.slot_feature_dim
        if self.owner_emb is not None:
            input_dim += owner_dim
        if self.slot_emb is not None:
            input_dim += slot_dim
        self.input_linear = nn.Linear(input_dim, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.input_act = nn.SiLU()
        self.blocks = nn.ModuleList(
            [
                GraphTransformerBlock(hidden_dim=hidden_dim, heads=heads, cond_dim=cond_hidden_dim)
                for _ in range(num_layers)
            ]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, decoder_hidden_dim),
            nn.SiLU(),
            nn.Linear(decoder_hidden_dim, xt_dim),
        )

    def config_dict(self) -> dict[str, int]:
        return {
            "num_owners": self.num_owners,
            "num_slots": self.num_slots,
            "cond_dim": self.cond_dim,
            "xt_dim": self.xt_dim,
            "owner_dim": self.owner_dim,
            "slot_dim": self.slot_dim,
            "slot_feature_dim": self.slot_feature_dim,
            "time_dim": self.time_dim,
            "cond_hidden_dim": self.cond_hidden_dim,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "num_layers": self.num_layers,
            "decoder_hidden_dim": self.decoder_hidden_dim,
        }

    def forward(
        self,
        xt: torch.Tensor,
        t: torch.Tensor | int,
        edge_index: torch.Tensor,
        mask: torch.Tensor,
        node_mask: torch.Tensor,
        owner_ids: torch.Tensor,
        slot_ids: torch.Tensor | None,
        active_frac: torch.Tensor,
        slot_features: torch.Tensor | None,
        cond: torch.Tensor,
        batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if batch is None:
            batch = torch.zeros(xt.shape[0], dtype=torch.long, device=xt.device)
        if cond.ndim != 2:
            raise ValueError(f"cond must be rank-2 [num_graphs, cond_dim], got {tuple(cond.shape)}")
        if active_frac.ndim == 1:
            active_frac = active_frac.unsqueeze(-1)
        if isinstance(t, int):
            t = torch.full((cond.shape[0],), t, device=xt.device, dtype=torch.long)
        elif t.ndim == 0:
            t = torch.full((cond.shape[0],), int(t.item()), device=xt.device, dtype=torch.long)
        elif t.ndim != 1:
            raise ValueError(f"t must be int or rank-1 tensor, got shape {tuple(t.shape)}")

        time_graph = self.time_mlp(t)
        cond_graph = self.cond_mlp(cond)
        time_node = time_graph[batch]
        cond_node = cond_graph[batch]

        features = [xt]
        if self.owner_emb is not None:
            features.append(self.owner_emb(owner_ids))
        if self.slot_emb is not None:
            if slot_ids is None:
                raise ValueError("slot_ids are required when num_slots > 0")
            features.append(self.slot_emb(slot_ids))
        if active_frac.ndim == 1:
            active_frac = active_frac.unsqueeze(-1)
        features.append(active_frac)
        if self.slot_feature_dim > 0:
            if slot_features is None:
                raise ValueError("slot_features are required when slot_feature_dim > 0")
            features.append(slot_features)
        features.extend((time_node, cond_node))

        h = torch.cat(features, dim=-1)
        h = self.input_linear(h)
        h = self.input_norm(h)
        h = self.input_act(h)
        h = h * node_mask.unsqueeze(-1)

        for block in self.blocks:
            h = block(h=h, edge_index=edge_index, cond_per_node=cond_node, node_mask=node_mask)

        eps_hat = self.decoder(h)
        return eps_hat * mask
