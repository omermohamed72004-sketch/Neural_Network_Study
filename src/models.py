"""Phase 3 Compact, Regularized PyTorch Architectures for Heteroscedastic BP Tracking.

Models (~200k–400k params for waveform models, ~29k params for tabular baseline):
  - `TabularContextMLP`: 3-layer MLP (input_dim -> 128 -> 128 -> 64 -> 6) with LayerNorm,
    SiLU, Dropout(0.2), using scalar context features only.
  - `ResNet1DFiLM`: Compact 1D ResNet (stem 2->32 + 4 stages [32, 64, 96, 128],
    kernels [7, 7, 5, 5], BatchNorm1d, SiLU, Dropout1d(0.1), Global Avg+Max pooling -> 256)
    with FiLM conditioning initialized to exact identity (gamma=1, beta=0), plus optional
    `fusion_mode="concat"` late-fusion ablation.

All models output `(mu, log_var)` each of shape `(B, 3)` for `[delta_map, delta_sbp, delta_dbp]`,
with `log_var` clamped to `[log_var_min, log_var_max]`.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total number of trainable scalar parameters in a PyTorch module."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class TabularContextMLP(nn.Module):
    """3-layer tabular baseline MLP taking scalar context features only (no waveforms)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 128, 64),
        dropout: float = 0.2,
        output_targets: int = 3,
        log_var_min: float = -4.0,
        log_var_max: float = 7.5,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        if len(hidden_dims) != 3:
            raise ValueError(f"Expected 3 hidden dims for TabularContextMLP, got {hidden_dims}")

        self.input_dim = int(input_dim)
        self.output_targets = int(output_targets)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)

        h1, h2, h3 = (int(d) for d in hidden_dims)
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, h1),
            nn.LayerNorm(h1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, h3),
            nn.LayerNorm(h3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(h3, 2 * self.output_targets),
        )

        n_params = count_trainable_parameters(self)
        if verbose:
            print(f"[TabularContextMLP | input_dim={self.input_dim}] Trainable parameters: {n_params:,}")

    def forward(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.net(context)
        mu = out[:, : self.output_targets]
        log_var = torch.clamp(out[:, self.output_targets :], min=self.log_var_min, max=self.log_var_max)
        return mu, log_var


class ResBlock1D(nn.Module):
    """1D Residual block with optional FiLM modulation applied after BatchNorm."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 5,
        stride: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act = nn.SiLU()
        self.drop = nn.Dropout1d(dropout) if dropout > 0.0 else nn.Identity()

        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        gamma: torch.Tensor | None = None,
        beta: torch.Tensor | None = None,
    ) -> torch.Tensor:
        identity = self.shortcut(x)

        h = self.bn1(self.conv1(x))
        if gamma is not None and beta is not None:
            h = gamma * h + beta
        h = self.drop(self.act(h))

        h = self.bn2(self.conv2(h))
        if gamma is not None and beta is not None:
            h = gamma * h + beta

        return self.act(h + identity)


class FiLMGenerator(nn.Module):
    """Projects scalar context (cond_dim -> 64 -> 64) to per-stage (gamma, beta) pairs.

    Final projection linear layer is zero-initialized with +1.0 residual bias on gamma,
    ensuring exact identity conditioning (gamma == 1.0, beta == 0.0) at training step 0.
    """

    def __init__(
        self,
        cond_dim: int,
        stage_channels: Sequence[int],
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.stage_channels = [int(c) for c in stage_channels]
        self.hidden_dim = int(hidden_dim)

        self.encoder = nn.Sequential(
            nn.Linear(self.cond_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.SiLU(),
        )
        total_out = 2 * sum(self.stage_channels)
        self.to_film = nn.Linear(self.hidden_dim, total_out)

        # Exact identity initialization: gamma = 1 + 0 = 1.0, beta = 0.0
        nn.init.zeros_(self.to_film.weight)
        nn.init.zeros_(self.to_film.bias)

    def encode_context(self, context: torch.Tensor) -> torch.Tensor:
        return self.encoder(context)

    def forward(self, context: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        emb = self.encoder(context)
        raw = self.to_film(emb)
        params: list[tuple[torch.Tensor, torch.Tensor]] = []
        offset = 0
        for ch in self.stage_channels:
            delta_gamma = raw[:, offset : offset + ch]
            beta = raw[:, offset + ch : offset + 2 * ch]
            gamma = (1.0 + delta_gamma).unsqueeze(-1)
            beta_u = beta.unsqueeze(-1)
            params.append((gamma, beta_u))
            offset += 2 * ch
        return params


class ResNet1DFiLM(nn.Module):
    """Compact 1D ResNet with FiLM (or late-concat) context conditioning for [ECG, PPG] windows."""

    def __init__(
        self,
        cond_dim: int,
        model_type: str = "film_vaso",
        fusion_mode: str = "film",
        in_channels: int = 2,
        stem_channels: int = 32,
        stage_channels: Sequence[int] = (32, 64, 96, 128),
        stage_kernels: Sequence[int] = (7, 7, 5, 5),
        dropout: float = 0.1,
        film_hidden: int = 64,
        head_hidden: int = 128,
        head_dropout: float = 0.2,
        output_targets: int = 3,
        log_var_min: float = -4.0,
        log_var_max: float = 7.5,
        verbose: bool = True,
    ) -> None:
        super().__init__()
        if model_type not in {"vanilla_sensor", "film_vaso"}:
            raise ValueError(f"Unsupported model_type '{model_type}'. Use 'vanilla_sensor' or 'film_vaso'.")
        if fusion_mode not in {"film", "concat"}:
            raise ValueError(f"Unsupported fusion_mode '{fusion_mode}'. Use 'film' or 'concat'.")
        if len(stage_channels) != 4 or len(stage_kernels) != 4:
            raise ValueError("Expected 4 residual stages for ResNet1DFiLM.")

        self.cond_dim = int(cond_dim)
        self.model_type = model_type
        self.fusion_mode = fusion_mode
        self.stage_channels = [int(c) for c in stage_channels]
        self.output_targets = int(output_targets)
        self.log_var_min = float(log_var_min)
        self.log_var_max = float(log_var_max)

        # Stem: 2 -> 32, stride 2 + MaxPool stride 2 (1250 -> 313)
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, stem_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(stem_channels),
            nn.SiLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        # 4 residual stages with stride-2 downsampling on stages 1, 2, 3
        strides = (1, 2, 2, 2)
        stages = []
        prev_ch = int(stem_channels)
        for out_ch, k, s in zip(self.stage_channels, stage_kernels, strides):
            stages.append(
                ResBlock1D(
                    in_channels=prev_ch,
                    out_channels=int(out_ch),
                    kernel_size=int(k),
                    stride=s,
                    dropout=dropout,
                )
            )
            prev_ch = int(out_ch)
        self.stages = nn.ModuleList(stages)

        # Context conditioning module
        if self.fusion_mode == "film":
            self.film = FiLMGenerator(
                cond_dim=self.cond_dim,
                stage_channels=self.stage_channels,
                hidden_dim=film_hidden,
            )
            self.context_encoder = None
            head_in_dim = 2 * self.stage_channels[-1]  # 256 (AvgPool + MaxPool)
        else:
            self.film = None
            self.context_encoder = nn.Sequential(
                nn.Linear(self.cond_dim, film_hidden),
                nn.LayerNorm(film_hidden),
                nn.SiLU(),
                nn.Linear(film_hidden, film_hidden),
                nn.LayerNorm(film_hidden),
                nn.SiLU(),
            )
            head_in_dim = 2 * self.stage_channels[-1] + int(film_hidden)  # 256 + 64 = 320

        self.head = nn.Sequential(
            nn.Linear(head_in_dim, head_hidden),
            nn.LayerNorm(head_hidden),
            nn.SiLU(),
            nn.Dropout(head_dropout),
            nn.Linear(head_hidden, 2 * self.output_targets),
        )

        n_params = count_trainable_parameters(self)
        if verbose:
            print(
                f"[ResNet1DFiLM | type={self.model_type} | fusion={self.fusion_mode} | "
                f"cond_dim={self.cond_dim}] Trainable parameters: {n_params:,}"
            )

    def get_film_params(self, context: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return per-stage (gamma, beta) FiLM modulation tensors."""
        if self.film is None:
            raise RuntimeError("get_film_params() is only available when fusion_mode='film'.")
        return self.film(context)

    def forward(
        self,
        waveform: torch.Tensor,
        context: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(waveform)

        if self.fusion_mode == "film":
            assert self.film is not None
            film_params = self.film(context)
            for stage, (gamma, beta) in zip(self.stages, film_params):
                h = stage(h, gamma=gamma, beta=beta)
            pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        else:
            assert self.context_encoder is not None
            for stage in self.stages:
                h = stage(h)
            wf_emb = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
            ctx_emb = self.context_encoder(context)
            pooled = torch.cat([wf_emb, ctx_emb], dim=-1)

        out = self.head(pooled)
        mu = out[:, : self.output_targets]
        log_var = torch.clamp(out[:, self.output_targets :], min=self.log_var_min, max=self.log_var_max)
        return mu, log_var


def build_model(
    model_name: str,
    cond_dim: int,
    model_config: Mapping[str, Any] | None = None,
    fusion_mode_override: str | None = None,
    verbose: bool = True,
) -> nn.Module:
    """Instantiate a Phase 3 model by name from config."""
    cfg = dict(model_config or {})
    log_var_min = float(cfg.get("log_var_min", -4.0))
    log_var_max = float(cfg.get("log_var_max", 7.5))

    if model_name == "tabular_drug_only":
        mlp_cfg = cfg.get("mlp", {})
        return TabularContextMLP(
            input_dim=cond_dim,
            hidden_dims=mlp_cfg.get("hidden_dims", (128, 128, 64)),
            dropout=float(mlp_cfg.get("dropout", 0.2)),
            log_var_min=log_var_min,
            log_var_max=log_var_max,
            verbose=verbose,
        )

    if model_name in {"vanilla_sensor", "film_vaso"}:
        res_cfg = cfg.get("resnet", {})
        fusion_mode = fusion_mode_override or str(res_cfg.get("fusion_mode", "film"))
        return ResNet1DFiLM(
            cond_dim=cond_dim,
            model_type=model_name,
            fusion_mode=fusion_mode,
            stem_channels=int(res_cfg.get("stem_channels", 32)),
            stage_channels=res_cfg.get("stage_channels", (32, 64, 96, 128)),
            stage_kernels=res_cfg.get("stage_kernels", (7, 7, 5, 5)),
            dropout=float(res_cfg.get("dropout", 0.1)),
            film_hidden=int(res_cfg.get("film_hidden", 64)),
            head_hidden=int(res_cfg.get("head_hidden", 128)),
            head_dropout=float(res_cfg.get("head_dropout", 0.2)),
            log_var_min=log_var_min,
            log_var_max=log_var_max,
            verbose=verbose,
        )

    raise ValueError(
        f"Unknown model_name '{model_name}'. Expected one of "
        f"['tabular_drug_only', 'vanilla_sensor', 'film_vaso']."
    )
