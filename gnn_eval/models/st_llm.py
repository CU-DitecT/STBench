from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class GraphConvolution(nn.Module):
    """The graph layer exactly as in the ST-LLM reference implementation."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(input_dim, output_dim))
        self.bias = nn.Parameter(torch.empty(output_dim))
        bound = 1.0 / output_dim**0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(
        self, inputs: torch.Tensor, adjacency: torch.Tensor
    ) -> torch.Tensor:
        support = torch.einsum("bcni,cj->bjni", inputs, self.weight)
        # The repeated `nn` index in the source contracts the adjacency
        # diagonal. Preserve it; changing to a conventional GCN changes parity.
        output = torch.einsum("nn,bmnc->bmnc", adjacency, support)
        return (output.permute(0, 3, 2, 1) + self.bias).permute(0, 3, 2, 1)


class GCN(nn.Module):
    def __init__(
        self, input_dim: int, hidden_dim: int, output_dim: int, dropout: float
    ):
        super().__init__()
        self.first = GraphConvolution(input_dim, hidden_dim)
        self.second = GraphConvolution(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(
        self, inputs: torch.Tensor, adjacency: torch.Tensor
    ) -> torch.Tensor:
        values = F.relu(self.first(inputs, adjacency))
        values = F.dropout(values, self.dropout, training=self.training)
        return F.log_softmax(self.second(values, adjacency), dim=1)


class GPTBackbone(nn.Module):
    def __init__(
        self,
        model_name: str,
        layers: int,
        local_files_only: bool,
        pretrained: bool,
    ):
        super().__init__()
        try:
            from transformers.models.gpt2.configuration_gpt2 import GPT2Config
            from transformers.models.gpt2.modeling_gpt2 import GPT2Model
        except ImportError as error:
            raise RuntimeError(
                "ST-LLM requires the 'transformers' package; install the "
                "project dependencies before selecting this model"
            ) from error
        if pretrained:
            try:
                self.gpt2 = GPT2Model.from_pretrained(
                    model_name,
                    output_attentions=True,
                    output_hidden_states=True,
                    local_files_only=local_files_only,
                )
            except OSError as error:
                raise RuntimeError(
                    f"Could not load pretrained {model_name!r} for ST-LLM. "
                    "Set local_files_only=false once to download it, or provide "
                    "a local Hugging Face model path."
                ) from error
        else:
            self.gpt2 = GPT2Model(
                GPT2Config(
                    n_layer=layers,
                    output_attentions=True,
                    output_hidden_states=True,
                )
            )
        self.gpt2.h = self.gpt2.h[:layers]
        for name, parameter in self.gpt2.named_parameters():
            parameter.requires_grad = "ln" in name or "wpe" in name

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.gpt2(inputs_embeds=values).last_hidden_state


class STLLM(nn.Module):
    """Faithful six-layer pretrained GPT-2 ST-LLM port."""

    def __init__(
        self,
        num_nodes: int,
        horizon: int,
        adjacency: torch.Tensor,
        history: int = 5,
        input_dim: int = 1,
        graph_hidden_dim: int = 64,
        gpt_dim: int = 768,
        gpt_layers: int | None = None,
        layers: int | None = None,
        dropout: float = 0.1,
        pretrained_model: str = "gpt2",
        local_files_only: bool = False,
        pretrained: bool = True,
        **_: Any,
    ):
        super().__init__()
        if gpt_dim != 768:
            raise ValueError("The faithful GPT-2 backbone requires gpt_dim=768")
        self.nodes = num_nodes
        self.register_buffer("adjacency", adjacency)
        self.start = nn.Conv2d(history * input_dim, gpt_dim, 1)
        self.gcn = GCN(gpt_dim, graph_hidden_dim, gpt_dim, dropout)
        self.gpt = GPTBackbone(
            pretrained_model,
            gpt_layers if gpt_layers is not None else (layers or 6),
            local_files_only,
            pretrained,
        )
        self.regression = nn.Conv2d(gpt_dim, horizon, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch, _, nodes, _ = inputs.shape
        values = inputs.transpose(1, 2).contiguous().view(batch, nodes, -1)
        values = self.start(values.transpose(1, 2).unsqueeze(-1))
        values = self.gcn(values, self.adjacency) + values
        values = self.gpt(values.permute(0, 2, 1, 3).squeeze(-1))
        return self.regression(values.permute(0, 2, 1).unsqueeze(-1))
