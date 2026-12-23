"""One configurable class covers RNN / LSTM / GRU, uni- or bi-directional, with an optional CNN front-end.

Input  (batch, time, features)  ->  logits (batch, num_classes).
The legacy notebook models map to presets: lstm, bilstm, cnn_bilstm (see configs/models.yaml).
"""
from __future__ import annotations

import torch
import torch.nn as nn

class LiGRU(nn.Module):
    """Light GRU (Ravanelli et al., 2018): no reset gate, ReLU candidate, batch-norm on the input projections.

    Returns (output, h_n) with the same shapes as nn.GRU.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, batch_first: bool = True,
                 dropout: float = 0.0, bidirectional: bool = False):
        super().__init__()
        self.num_layers, self.dirs = num_layers, 2 if bidirectional else 1
        self.w, self.bn, self.u = nn.ModuleList(), nn.ModuleList(), nn.ParameterList()
        self.drop = nn.Dropout(dropout)
        for layer in range(num_layers):
            in_dim = input_size if layer == 0 else hidden_size * self.dirs
            for _ in range(self.dirs):
                self.w.append(nn.Linear(in_dim, 2 * hidden_size, bias=False))
                self.bn.append(nn.BatchNorm1d(2 * hidden_size))
                u = torch.empty(2, hidden_size, hidden_size)
                for m in u:
                    nn.init.orthogonal_(m)
                self.u.append(nn.Parameter(u))

    def forward(self, x: torch.Tensor):
        finals = []
        for layer in range(self.num_layers):
            outs = []
            for d in range(self.dirs):
                i = layer * self.dirs + d
                seq = x.flip(1) if d else x
                proj = self.bn[i](self.w[i](seq).transpose(1, 2)).transpose(1, 2)
                wz, wh = proj.chunk(2, dim=-1)
                uz, uh = self.u[i][0], self.u[i][1]
                h = wz.new_zeros(wz.size(0), wz.size(2))
                steps = []
                for t in range(wz.size(1)):
                    z = torch.sigmoid(wz[:, t] + h @ uz)
                    h = z * h + (1 - z) * torch.relu(wh[:, t] + h @ uh)
                    steps.append(h)
                out = torch.stack(steps, dim=1)
                finals.append(h)
                outs.append(out.flip(1) if d else out)
            x = torch.cat(outs, dim=-1)
            if layer < self.num_layers - 1:
                x = self.drop(x)
        return x, torch.stack(finals)


_RNNS = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU, "ligru": LiGRU}


class SequenceClassifier(nn.Module):
    def __init__(self, input_size: int, num_classes: int, rnn_type: str = "lstm", hidden_size: int = 128,
                 num_layers: int = 2, bidirectional: bool = False, dropout: float = 0.3,
                 cnn_channels: list[int] | None = None, cnn_kernel: int = 3, pooling: str = "last"):
        super().__init__()
        if rnn_type not in _RNNS:
            raise ValueError(f"rnn_type must be one of {list(_RNNS)}")
        if pooling not in ("last", "mean", "attention"):
            raise ValueError("pooling must be 'last', 'mean' or 'attention'")
        self.rnn_type, self.hidden_size, self.num_layers = rnn_type, hidden_size, num_layers
        self.num_dirs = 2 if bidirectional else 1
        self.pooling = pooling

        layers: list[nn.Module] = []
        in_ch = input_size
        for i, ch in enumerate(cnn_channels or []):
            layers += [nn.Conv1d(in_ch, ch, cnn_kernel, padding=cnn_kernel // 2), nn.BatchNorm1d(ch), nn.ReLU()]
            if i == 0:
                layers.append(nn.MaxPool1d(2))        # halve the time axis once (as in the legacy CNN-BiLSTM)
            in_ch = ch
        self.cnn = nn.Sequential(*layers) if layers else None

        self.rnn = _RNNS[rnn_type](in_ch, hidden_size, num_layers=num_layers, batch_first=True,
                                   dropout=dropout if num_layers > 1 else 0.0, bidirectional=bidirectional)
        self.dropout = nn.Dropout(dropout)
        out_dim = hidden_size * self.num_dirs
        self.attn = (nn.Sequential(nn.Linear(out_dim, 64), nn.Tanh(), nn.Linear(64, 1))
                     if pooling == "attention" else None)
        self.fc = nn.Linear(hidden_size * self.num_dirs, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.cnn is not None:
            x = self.cnn(x.transpose(1, 2)).transpose(1, 2)    # conv wants (B, C, T)
        out, h = self.rnn(x)
        if self.pooling == "mean":
            rep = out.mean(dim=1)
        elif self.pooling == "attention":
            rep = (torch.softmax(self.attn(out), dim=1) * out).sum(dim=1)
        else:
            if self.rnn_type == "lstm":
                h = h[0]
            # h: (layers*dirs, B, H) -> last layer, all directions -> (B, dirs*H)
            h = h.view(self.num_layers, self.num_dirs, x.size(0), self.hidden_size)[-1]
            rep = h.transpose(0, 1).reshape(x.size(0), -1)
        return self.fc(self.dropout(rep))


def build_model(models_cfg: dict, preset: str, input_size: int, num_classes: int) -> SequenceClassifier:
    if preset not in models_cfg["presets"]:
        raise KeyError(f"Unknown model preset '{preset}'. Known: {list(models_cfg['presets'])}")
    params = {**models_cfg.get("defaults", {}), **models_cfg["presets"][preset]}
    params["cnn_kernel"] = params.get("cnn_kernel", 3)
    return SequenceClassifier(input_size=input_size, num_classes=num_classes, **params)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
