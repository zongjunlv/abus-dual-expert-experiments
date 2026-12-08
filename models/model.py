"""Torchvision backbones and the shared tri-planar input pipeline."""
from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models
import torchvision.models.video as tv_video


def _adapt_video_first_conv(model: nn.Module, in_chans: int):
    """将 torchvision.video 预训练权重的首层 3 通道卷积适配为 in_chans 通道。"""
    if in_chans == 3:
        return model
    conv1 = model.stem[0] if hasattr(model, "stem") else getattr(model, "conv1", None)
    if conv1 is None:
        return model
    new_conv = nn.Conv3d(
        in_channels=in_chans,
        out_channels=conv1.out_channels,
        kernel_size=conv1.kernel_size,
        stride=conv1.stride,
        padding=conv1.padding,
        bias=conv1.bias is not None,
    )
    with torch.no_grad():
        if in_chans == 1:
            w = conv1.weight.mean(dim=1, keepdim=True)
            new_conv.weight.copy_(w)
        else:
            # 随机初始化非预训练通道，其余沿用原权重
            new_conv.weight.zero_()
            repeat = torch.ceil(torch.tensor(in_chans / 3)).int().item()
            w = conv1.weight.repeat(1, repeat, 1, 1, 1)[:, :in_chans]
            new_conv.weight.copy_(w / repeat)
        if conv1.bias is not None:
            new_conv.bias.copy_(conv1.bias)
    if hasattr(model, "stem"):
        model.stem[0] = new_conv
    else:
        model.conv1 = new_conv
    return model


class _VideoClassifierTrainingMixin:
    """Expose head warmup and differential-LR groups without re-keying fc."""

    backbone: nn.Module
    classifier_parameter_prefixes: tuple[str, ...] = ("fc.",)

    def _is_classifier_parameter(self, name: str) -> bool:
        return name.startswith(self.classifier_parameter_prefixes)

    def supports_head_warmup(self) -> bool:
        return True

    def set_backbone_trainable(self, trainable: bool) -> None:
        for name, parameter in self.backbone.named_parameters():
            parameter.requires_grad = bool(trainable) or self._is_classifier_parameter(name)

    def get_param_groups(
        self,
        base_lr: float,
        backbone_lr_scale: float,
        weight_decay: float,
    ) -> list[dict]:
        backbone_parameters = []
        classifier_parameters = []
        for name, parameter in self.backbone.named_parameters():
            if self._is_classifier_parameter(name):
                classifier_parameters.append(parameter)
            else:
                backbone_parameters.append(parameter)
        return [
            {
                "params": backbone_parameters,
                "lr": base_lr * backbone_lr_scale,
                "weight_decay": weight_decay,
            },
            {
                "params": classifier_parameters,
                "lr": base_lr,
                "weight_decay": weight_decay,
            },
        ]


class R3DClassifier(_VideoClassifierTrainingMixin, nn.Module):
    """
    torchvision R3D-18 分类封装，可作为 I3D 类基线（Kinetics400 预训练）。
    """

    def __init__(self, num_classes: int = 3, in_chans: int = 1, pretrained: bool = True):
        super().__init__()
        weights = tv_video.R3D_18_Weights.KINETICS400_V1 if pretrained else None
        self.backbone = tv_video.r3d_18(weights=weights)
        self.backbone = _adapt_video_first_conv(self.backbone, in_chans)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)
        self.variant = "r3d_18"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class ConvNeXtTriPlanar25DMILClassifier(nn.Module):
    """Hierarchical 2.5D MIL over all three orthogonal ABUS planes.

    Each plane contributes ordered three-slice ImageNet-compatible instances.
    A shared ConvNeXt encoder keeps the parameter count controlled, while plane
    embeddings and one cross-plane Transformer let the classifier reconstruct
    complementary volumetric morphology without using a conventional 3D CNN.
    """

    def __init__(
        self,
        num_classes: int = 3,
        in_chans: int = 1,
        pretrained: bool = True,
        num_slices_per_plane: int = 24,
        embed_dim: int = 384,
        num_heads: int = 6,
        num_layers: int = 3,
        feedforward_dim: int = 1536,
        dropout: float = 0.1,
        ablation: str = "full",
    ):
        super().__init__()
        if in_chans != 1:
            raise ValueError("ConvNeXtTriPlanar25DMILClassifier expects in_chans=1.")
        if num_slices_per_plane <= 0:
            raise ValueError("num_slices_per_plane must be positive.")
        if num_heads <= 0 or embed_dim <= 0 or embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be positive and divisible by num_heads.")
        if num_layers <= 0 or feedforward_dim <= 0:
            raise ValueError("num_layers and feedforward_dim must be positive.")
        supported_ablations = {
            "full", "center_only", "mean_pool", "no_position", "no_plane", "z_only",
        }
        if ablation not in supported_ablations:
            raise ValueError(f"Unsupported TriMIL ablation: {ablation}.")

        weights = tv_models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = tv_models.convnext_tiny(weights=weights)
        classifier = self.backbone.classifier[-1]
        if not isinstance(classifier, nn.Linear):
            raise RuntimeError("Unexpected torchvision ConvNeXt classifier layout.")
        self.feature_dim = classifier.in_features
        self.backbone.classifier[-1] = nn.Identity()

        self.projection = nn.Linear(self.feature_dim, embed_dim)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(
            torch.empty(1, num_slices_per_plane, embed_dim)
        )
        self.plane_embedding = nn.Parameter(torch.empty(1, 3, 1, embed_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.sequence_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.sequence_norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.num_slices_per_plane = int(num_slices_per_plane)
        self.register_buffer(
            "input_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "input_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        nn.init.trunc_normal_(self.plane_embedding, std=0.02)
        # Preserve the full model's original initialization order and state keys.
        # Disabled components are removed only after that initialization, so all
        # retained initial weights match a full model built from the same seed.
        self.ablation = ablation
        self.plane_axes = (4,) if ablation == "z_only" else (4, 3, 2)
        if ablation == "no_position":
            self.position_embedding = None
        elif ablation == "no_plane":
            self.plane_embedding = None
        elif ablation == "mean_pool":
            self.cls_token = None
            self.sequence_encoder = nn.Identity()
        elif ablation == "z_only":
            self.plane_embedding = nn.Parameter(
                self.plane_embedding[:, :1].detach().clone()
            )
        self.variant = "convnext_tiny_triplanar_25d_mil"
        if ablation != "full":
            self.variant += f"_{ablation}"
        # Plain metadata is intentionally not added to state_dict, preserving
        # strict reload of existing full checkpoints. The named CLI model choice
        # fixes this configuration when loading each ablation checkpoint.
        self.ablation_config = {
            "ablation": ablation,
            "plane_axes": self.plane_axes,
            "plane_order": ("Z",) if ablation == "z_only" else ("Z", "Y", "X"),
            "num_slices_per_plane": self.num_slices_per_plane,
            "num_instances": len(self.plane_axes) * self.num_slices_per_plane,
            "neighbor_offsets": (0, 0, 0) if ablation == "center_only" else (-1, 0, 1),
            "aggregation": "mean" if ablation == "mean_pool" else "cls_transformer",
            "position_embedding": self.position_embedding is not None,
            "plane_embedding": self.plane_embedding is not None,
            "mean_pool_embedding_effect": (
                "instance embeddings average to a learned constant offset"
                if ablation == "mean_pool" else None
            ),
        }

    def supports_head_warmup(self) -> bool:
        return True

    def set_backbone_trainable(self, trainable: bool) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = bool(trainable)
        for name, parameter in self.named_parameters():
            if not name.startswith("backbone."):
                parameter.requires_grad = True

    def get_param_groups(self, base_lr: float, backbone_lr_scale: float, weight_decay: float):
        backbone_parameters = list(self.backbone.parameters())
        backbone_ids = {id(parameter) for parameter in backbone_parameters}
        head_parameters = [
            parameter for parameter in self.parameters() if id(parameter) not in backbone_ids
        ]
        return [
            {"params": backbone_parameters, "lr": base_lr * backbone_lr_scale,
             "weight_decay": weight_decay},
            {"params": head_parameters, "lr": base_lr, "weight_decay": weight_decay},
        ]

    def _uniform_slice_indices(self, size: int, device: torch.device) -> torch.Tensor:
        if size <= 0:
            raise ValueError("ABUS plane axis must be positive.")
        return torch.linspace(
            0, size - 1, steps=self.num_slices_per_plane, device=device
        ).round().long()

    def _select_plane_instances(self, x: torch.Tensor, axis: int) -> torch.Tensor:
        if x.ndim != 5 or x.shape[1] != 1:
            raise ValueError(f"Expected [B, 1, X, Y, Z], got {tuple(x.shape)}.")
        if axis not in (2, 3, 4):
            raise ValueError("axis must be one of X=2, Y=3, Z=4.")
        centers = self._uniform_slice_indices(x.shape[axis], x.device)
        if self.ablation == "center_only":
            neighbors = centers.unsqueeze(1).expand(-1, 3)
        else:
            neighbors = torch.stack((centers - 1, centers, centers + 1), dim=1)
        neighbors = neighbors.clamp(0, x.shape[axis] - 1)
        selected = x.index_select(axis, neighbors.flatten())
        remaining = [dimension for dimension in (2, 3, 4) if dimension != axis]
        selected = selected.permute(0, axis, 1, *remaining)
        return selected.reshape(
            x.shape[0] * self.num_slices_per_plane, 3,
            x.shape[remaining[0]], x.shape[remaining[1]],
        )

    def _encode_plane(self, x: torch.Tensor, axis: int) -> torch.Tensor:
        instances = self._select_plane_instances(x, axis)
        instances = (instances - self.input_mean) / self.input_std
        return self.backbone(instances).reshape(
            x.shape[0], self.num_slices_per_plane, self.feature_dim
        )

    def _aggregate_triplanar_features(self, features: torch.Tensor) -> torch.Tensor:
        expected = (len(self.plane_axes), self.num_slices_per_plane, self.feature_dim)
        if features.ndim != 4 or tuple(features.shape[1:]) != expected:
            raise ValueError(f"Expected [B, {expected}], got {tuple(features.shape)}.")
        tokens = self.projection(features)
        if self.position_embedding is not None:
            tokens = tokens + self.position_embedding.unsqueeze(1)
        if self.plane_embedding is not None:
            tokens = tokens + self.plane_embedding
        tokens = tokens.flatten(1, 2)
        if self.ablation == "mean_pool":
            return self.sequence_norm(tokens.mean(dim=1))
        cls_token = self.cls_token.expand(features.shape[0], -1, -1)
        encoded = self.sequence_encoder(torch.cat((cls_token, tokens), dim=1))
        return self.sequence_norm(encoded[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = torch.stack(
            [self._encode_plane(x, axis) for axis in self.plane_axes], dim=1
        )
        return self.classifier(self._aggregate_triplanar_features(features))
