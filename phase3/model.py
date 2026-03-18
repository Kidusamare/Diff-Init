from __future__ import annotations

import math
from typing import Dict, Mapping

import torch
import torch.nn as nn
from torch_geometric.nn import HeteroConv, SAGEConv, TransformerConv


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

    def config_dict(self) -> Dict[str, int | str]:
        return {
            "model_kind": "homogeneous",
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


class RowSlotHeteroBlock(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, cond_dim: int, edge_attr_dim: int = 3) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim must be divisible by heads: {hidden_dim} vs {heads}")
        self.conv = HeteroConv(
            {
                ("row", "local", "row"): TransformerConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    beta=False,
                    dropout=0.0,
                ),
                ("slot", "contains", "row"): TransformerConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    beta=False,
                    dropout=0.0,
                    edge_dim=edge_attr_dim,
                ),
                ("row", "overlaps", "slot"): SAGEConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim,
                ),
                ("slot", "struct", "slot"): SAGEConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                ),
            },
            aggr="sum",
        )
        self.row_norm = nn.LayerNorm(hidden_dim)
        self.slot_norm = nn.LayerNorm(hidden_dim)
        self.row_film = FiLMConditioner(cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.slot_film = FiLMConditioner(cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.act = nn.SiLU()

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: Dict[tuple[str, str, str], torch.Tensor],
        cond_dict: Dict[str, torch.Tensor],
        node_mask_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        conv_edge_attr_dict = {}
        contains_key = ("slot", "contains", "row")
        if contains_key in edge_attr_dict:
            conv_edge_attr_dict[contains_key] = edge_attr_dict[contains_key]
        out_dict = self.conv(x_dict, edge_index_dict, edge_attr_dict=conv_edge_attr_dict)

        row = out_dict.get("row", torch.zeros_like(x_dict["row"])) + x_dict["row"]
        slot = out_dict.get("slot", torch.zeros_like(x_dict["slot"])) + x_dict["slot"]

        row = self.row_norm(row)
        slot = self.slot_norm(slot)

        row_gamma, row_beta = self.row_film(cond_dict["row"])
        slot_gamma, slot_beta = self.slot_film(cond_dict["slot"])

        row = self.act(row_gamma * row + row_beta) * node_mask_dict["row"].unsqueeze(-1)
        slot = self.act(slot_gamma * slot + slot_beta) * node_mask_dict["slot"].unsqueeze(-1)
        return {"row": row, "slot": slot}


class RowSlotHeteroDiffusionDenoiser(nn.Module):
    def __init__(
        self,
        cond_dim: int = 17,
        xt_dim: int = 13363,
        row_feature_dim: int = 3,
        slot_feature_dim: int = 9,
        time_dim: int = 128,
        cond_hidden_dim: int = 128,
        hidden_dim: int = 256,
        heads: int = 4,
        num_layers: int = 4,
        decoder_hidden_dim: int = 1024,
        edge_attr_dim: int = 3,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.xt_dim = int(xt_dim)
        self.row_feature_dim = int(row_feature_dim)
        self.slot_feature_dim = int(slot_feature_dim)
        self.time_dim = int(time_dim)
        self.cond_hidden_dim = int(cond_hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.num_layers = int(num_layers)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.edge_attr_dim = int(edge_attr_dim)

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
        self.row_input = nn.Linear(xt_dim + row_feature_dim + time_dim + cond_hidden_dim, hidden_dim)
        self.slot_input = nn.Linear(slot_feature_dim + time_dim + cond_hidden_dim, hidden_dim)
        self.row_input_norm = nn.LayerNorm(hidden_dim)
        self.slot_input_norm = nn.LayerNorm(hidden_dim)
        self.input_act = nn.SiLU()
        self.blocks = nn.ModuleList(
            [
                RowSlotHeteroBlock(
                    hidden_dim=hidden_dim,
                    heads=heads,
                    cond_dim=cond_hidden_dim,
                    edge_attr_dim=edge_attr_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, decoder_hidden_dim),
            nn.SiLU(),
            nn.Linear(decoder_hidden_dim, xt_dim),
        )

    def config_dict(self) -> Dict[str, int | str]:
        return {
            "model_kind": "rowslot_hetero",
            "cond_dim": self.cond_dim,
            "xt_dim": self.xt_dim,
            "row_feature_dim": self.row_feature_dim,
            "slot_feature_dim": self.slot_feature_dim,
            "time_dim": self.time_dim,
            "cond_hidden_dim": self.cond_hidden_dim,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "num_layers": self.num_layers,
            "decoder_hidden_dim": self.decoder_hidden_dim,
            "edge_attr_dim": self.edge_attr_dim,
        }

    def forward(
        self,
        xt: torch.Tensor,
        t: torch.Tensor | int,
        edge_index_dict: Dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: Dict[tuple[str, str, str], torch.Tensor],
        mask: torch.Tensor,
        node_mask: torch.Tensor,
        row_features_static: torch.Tensor,
        slot_features: torch.Tensor,
        slot_mask: torch.Tensor,
        cond: torch.Tensor,
        row_batch: torch.Tensor | None = None,
        slot_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if row_batch is None:
            row_batch = torch.zeros(xt.shape[0], dtype=torch.long, device=xt.device)
        if slot_batch is None:
            slot_batch = torch.zeros(slot_features.shape[0], dtype=torch.long, device=slot_features.device)
        if cond.ndim != 2:
            raise ValueError(f"cond must be rank-2 [num_graphs, cond_dim], got {tuple(cond.shape)}")
        if isinstance(t, int):
            t = torch.full((cond.shape[0],), t, device=xt.device, dtype=torch.long)
        elif t.ndim == 0:
            t = torch.full((cond.shape[0],), int(t.item()), device=xt.device, dtype=torch.long)
        elif t.ndim != 1:
            raise ValueError(f"t must be int or rank-1 tensor, got shape {tuple(t.shape)}")

        time_graph = self.time_mlp(t)
        cond_graph = self.cond_mlp(cond)

        row_time = time_graph[row_batch]
        row_cond = cond_graph[row_batch]
        slot_time = time_graph[slot_batch]
        slot_cond = cond_graph[slot_batch]

        row_h = torch.cat((xt, row_features_static, row_time, row_cond), dim=-1)
        row_h = self.row_input(row_h)
        row_h = self.row_input_norm(row_h)
        row_h = self.input_act(row_h) * node_mask.unsqueeze(-1)

        slot_h = torch.cat((slot_features, slot_time, slot_cond), dim=-1)
        slot_h = self.slot_input(slot_h)
        slot_h = self.slot_input_norm(slot_h)
        slot_h = self.input_act(slot_h) * slot_mask.unsqueeze(-1)

        x_dict = {"row": row_h, "slot": slot_h}
        cond_dict = {"row": row_cond, "slot": slot_cond}
        node_mask_dict = {"row": node_mask, "slot": slot_mask}

        for block in self.blocks:
            x_dict = block(
                x_dict=x_dict,
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
                cond_dict=cond_dict,
                node_mask_dict=node_mask_dict,
            )

        eps_hat = self.decoder(x_dict["row"])
        return eps_hat * mask


class RowSlotLayerTripartiteBlock(nn.Module):
    def __init__(self, hidden_dim: int, heads: int, cond_dim: int, edge_attr_dim: int = 3) -> None:
        super().__init__()
        if hidden_dim % heads != 0:
            raise ValueError(f"hidden_dim must be divisible by heads: {hidden_dim} vs {heads}")
        self.conv = HeteroConv(
            {
                ("row", "local", "row"): TransformerConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    beta=False,
                    dropout=0.0,
                ),
                ("slot", "contains", "row"): TransformerConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    beta=False,
                    dropout=0.0,
                    edge_dim=edge_attr_dim,
                ),
                ("row", "overlaps", "slot"): SAGEConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim,
                ),
                ("slot", "struct", "slot"): SAGEConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                ),
                ("slot", "belongs_to", "layer"): SAGEConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim,
                ),
                ("layer", "has_slot", "slot"): SAGEConv(
                    in_channels=(hidden_dim, hidden_dim),
                    out_channels=hidden_dim,
                ),
                ("layer", "forward", "layer"): SAGEConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim,
                ),
            },
            aggr="sum",
        )
        self.row_norm = nn.LayerNorm(hidden_dim)
        self.slot_norm = nn.LayerNorm(hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.row_film = FiLMConditioner(cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.slot_film = FiLMConditioner(cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.layer_film = FiLMConditioner(cond_dim=cond_dim, hidden_dim=hidden_dim)
        self.act = nn.SiLU()

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: Dict[tuple[str, str, str], torch.Tensor],
        cond_dict: Dict[str, torch.Tensor],
        node_mask_dict: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        conv_edge_attr_dict = {}
        contains_key = ("slot", "contains", "row")
        if contains_key in edge_attr_dict:
            conv_edge_attr_dict[contains_key] = edge_attr_dict[contains_key]
        out_dict = self.conv(x_dict, edge_index_dict, edge_attr_dict=conv_edge_attr_dict)

        row = out_dict.get("row", torch.zeros_like(x_dict["row"])) + x_dict["row"]
        slot = out_dict.get("slot", torch.zeros_like(x_dict["slot"])) + x_dict["slot"]
        layer = out_dict.get("layer", torch.zeros_like(x_dict["layer"])) + x_dict["layer"]

        row = self.row_norm(row)
        slot = self.slot_norm(slot)
        layer = self.layer_norm(layer)

        row_gamma, row_beta = self.row_film(cond_dict["row"])
        slot_gamma, slot_beta = self.slot_film(cond_dict["slot"])
        layer_gamma, layer_beta = self.layer_film(cond_dict["layer"])

        row = self.act(row_gamma * row + row_beta) * node_mask_dict["row"].unsqueeze(-1)
        slot = self.act(slot_gamma * slot + slot_beta) * node_mask_dict["slot"].unsqueeze(-1)
        layer = self.act(layer_gamma * layer + layer_beta) * node_mask_dict["layer"].unsqueeze(-1)
        return {"row": row, "slot": slot, "layer": layer}


class RowSlotLayerTripartiteDiffusionDenoiser(nn.Module):
    def __init__(
        self,
        cond_dim: int = 17,
        xt_dim: int = 13363,
        row_feature_dim: int = 3,
        slot_feature_dim: int = 9,
        layer_feature_dim: int = 9,
        time_dim: int = 128,
        cond_hidden_dim: int = 128,
        hidden_dim: int = 256,
        heads: int = 4,
        num_layers: int = 4,
        decoder_hidden_dim: int = 1024,
        edge_attr_dim: int = 3,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.xt_dim = int(xt_dim)
        self.row_feature_dim = int(row_feature_dim)
        self.slot_feature_dim = int(slot_feature_dim)
        self.layer_feature_dim = int(layer_feature_dim)
        self.time_dim = int(time_dim)
        self.cond_hidden_dim = int(cond_hidden_dim)
        self.hidden_dim = int(hidden_dim)
        self.heads = int(heads)
        self.num_layers = int(num_layers)
        self.decoder_hidden_dim = int(decoder_hidden_dim)
        self.edge_attr_dim = int(edge_attr_dim)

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
        self.row_input = nn.Linear(xt_dim + row_feature_dim + time_dim + cond_hidden_dim, hidden_dim)
        self.slot_input = nn.Linear(slot_feature_dim + time_dim + cond_hidden_dim, hidden_dim)
        self.layer_input = nn.Linear(layer_feature_dim + time_dim + cond_hidden_dim, hidden_dim)
        self.row_input_norm = nn.LayerNorm(hidden_dim)
        self.slot_input_norm = nn.LayerNorm(hidden_dim)
        self.layer_input_norm = nn.LayerNorm(hidden_dim)
        self.input_act = nn.SiLU()
        self.blocks = nn.ModuleList(
            [
                RowSlotLayerTripartiteBlock(
                    hidden_dim=hidden_dim,
                    heads=heads,
                    cond_dim=cond_hidden_dim,
                    edge_attr_dim=edge_attr_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, decoder_hidden_dim),
            nn.SiLU(),
            nn.Linear(decoder_hidden_dim, xt_dim),
        )

    def config_dict(self) -> Dict[str, int | str]:
        return {
            "model_kind": "rowslotlayer_tripartite",
            "cond_dim": self.cond_dim,
            "xt_dim": self.xt_dim,
            "row_feature_dim": self.row_feature_dim,
            "slot_feature_dim": self.slot_feature_dim,
            "layer_feature_dim": self.layer_feature_dim,
            "time_dim": self.time_dim,
            "cond_hidden_dim": self.cond_hidden_dim,
            "hidden_dim": self.hidden_dim,
            "heads": self.heads,
            "num_layers": self.num_layers,
            "decoder_hidden_dim": self.decoder_hidden_dim,
            "edge_attr_dim": self.edge_attr_dim,
        }

    def forward(
        self,
        xt: torch.Tensor,
        t: torch.Tensor | int,
        edge_index_dict: Dict[tuple[str, str, str], torch.Tensor],
        edge_attr_dict: Dict[tuple[str, str, str], torch.Tensor],
        mask: torch.Tensor,
        node_mask: torch.Tensor,
        row_features_static: torch.Tensor,
        slot_features: torch.Tensor,
        slot_mask: torch.Tensor,
        layer_features: torch.Tensor,
        layer_mask: torch.Tensor,
        cond: torch.Tensor,
        row_batch: torch.Tensor | None = None,
        slot_batch: torch.Tensor | None = None,
        layer_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if row_batch is None:
            row_batch = torch.zeros(xt.shape[0], dtype=torch.long, device=xt.device)
        if slot_batch is None:
            slot_batch = torch.zeros(slot_features.shape[0], dtype=torch.long, device=slot_features.device)
        if layer_batch is None:
            layer_batch = torch.zeros(layer_features.shape[0], dtype=torch.long, device=layer_features.device)
        if cond.ndim != 2:
            raise ValueError(f"cond must be rank-2 [num_graphs, cond_dim], got {tuple(cond.shape)}")
        if isinstance(t, int):
            t = torch.full((cond.shape[0],), t, device=xt.device, dtype=torch.long)
        elif t.ndim == 0:
            t = torch.full((cond.shape[0],), int(t.item()), device=xt.device, dtype=torch.long)
        elif t.ndim != 1:
            raise ValueError(f"t must be int or rank-1 tensor, got shape {tuple(t.shape)}")

        time_graph = self.time_mlp(t)
        cond_graph = self.cond_mlp(cond)

        row_time = time_graph[row_batch]
        row_cond = cond_graph[row_batch]
        slot_time = time_graph[slot_batch]
        slot_cond = cond_graph[slot_batch]
        layer_time = time_graph[layer_batch]
        layer_cond = cond_graph[layer_batch]

        row_h = torch.cat((xt, row_features_static, row_time, row_cond), dim=-1)
        row_h = self.row_input(row_h)
        row_h = self.row_input_norm(row_h)
        row_h = self.input_act(row_h) * node_mask.unsqueeze(-1)

        slot_h = torch.cat((slot_features, slot_time, slot_cond), dim=-1)
        slot_h = self.slot_input(slot_h)
        slot_h = self.slot_input_norm(slot_h)
        slot_h = self.input_act(slot_h) * slot_mask.unsqueeze(-1)

        layer_h = torch.cat((layer_features, layer_time, layer_cond), dim=-1)
        layer_h = self.layer_input(layer_h)
        layer_h = self.layer_input_norm(layer_h)
        layer_h = self.input_act(layer_h) * layer_mask.unsqueeze(-1)

        x_dict = {"row": row_h, "slot": slot_h, "layer": layer_h}
        cond_dict = {"row": row_cond, "slot": slot_cond, "layer": layer_cond}
        node_mask_dict = {"row": node_mask, "slot": slot_mask, "layer": layer_mask}

        for block in self.blocks:
            x_dict = block(
                x_dict=x_dict,
                edge_index_dict=edge_index_dict,
                edge_attr_dict=edge_attr_dict,
                cond_dict=cond_dict,
                node_mask_dict=node_mask_dict,
            )

        eps_hat = self.decoder(x_dict["row"])
        return eps_hat * mask


def build_denoiser(model_config: Mapping[str, object]) -> nn.Module:
    config = dict(model_config)
    model_kind = str(config.pop("model_kind", "homogeneous"))
    if model_kind == "rowslotlayer_tripartite":
        return RowSlotLayerTripartiteDiffusionDenoiser(**config)
    if model_kind == "rowslot_hetero":
        return RowSlotHeteroDiffusionDenoiser(**config)
    if model_kind == "homogeneous":
        return GraphDiffusionDenoiser(**config)
    raise ValueError(f"unsupported model_kind: {model_kind}")
