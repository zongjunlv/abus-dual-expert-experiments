"""Independent, paired-initialization models for the AIIM R2 protocol.

Historical models, factories and checkpoint keys are not changed. All image
selection and ImageNet channel normalization are inherited from the archived
TriMIL implementation; only this module defines the new aggregation controls.
"""
from __future__ import annotations

import hashlib
from contextlib import contextmanager
from typing import Iterable, Iterator

import torch
from torch import nn

from .model import ConvNeXtTriPlanar25DMILClassifier, R3DClassifier


R2_CONFIGURATIONS = ("R", "T11", "M", "T00", "C")


@contextmanager
def _cpu_initialization(seed: int) -> Iterator[None]:
    """Isolate CPU construction without changing caller/CUDA random streams."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        yield


def _fingerprint(named_parameters: Iterable[tuple[str, nn.Parameter]]) -> str:
    digest = hashlib.sha256()
    for name, parameter in sorted(named_parameters, key=lambda item: item[0]):
        tensor = parameter.detach().cpu().contiguous()
        digest.update(name.encode("utf8"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class TokenResidualMLP(nn.Module):
    """A shared per-token residual map, with no cross-token operation."""

    def __init__(self, dimension: int, hidden_dimension: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dimension)
        self.linear1 = nn.Linear(dimension, hidden_dimension)
        self.linear2 = nn.Linear(hidden_dimension, dimension)
        self.activation = nn.GELU()
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        residual = self.linear1(self.norm(tokens))
        residual = self.dropout1(self.activation(residual))
        return tokens + self.dropout2(self.linear2(residual))


class R2R3DClassifier(R3DClassifier):
    """Kinetics R3D with explicit encoder-only freezing and BN mode."""

    def __init__(self, seed: int, pretrained: bool = True):
        with _cpu_initialization(seed):
            super().__init__(num_classes=2, in_chans=1, pretrained=pretrained)
        self.r2_configuration = "R"
        self.r2_seed = int(seed)
        self._backbone_frozen = False

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        return (
            parameter
            for name, parameter in self.backbone.named_parameters()
            if not name.startswith("fc.")
        )

    def set_backbone_frozen(self, frozen: bool) -> None:
        self._backbone_frozen = bool(frozen)
        for parameter in self.encoder_parameters():
            parameter.requires_grad = not self._backbone_frozen
        for parameter in self.backbone.fc.parameters():
            parameter.requires_grad = True
        if self._backbone_frozen:
            self.backbone.eval()
            self.backbone.fc.train(self.training)
        else:
            self.backbone.train(self.training)

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.set_backbone_frozen(not trainable)

    def train(self, mode: bool = True) -> R2R3DClassifier:
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
            self.backbone.fc.train(mode)
        return self

    def common_parameter_fingerprints(self) -> dict[str, str]:
        return {
            "encoder": _fingerprint(
                (name, parameter)
                for name, parameter in self.backbone.named_parameters()
                if not name.startswith("fc.")
            ),
            "classifier": _fingerprint(self.backbone.fc.named_parameters()),
        }


class R2TriPlanarClassifier(ConvNeXtTriPlanar25DMILClassifier):
    """One shared image pipeline with orthogonal R2 aggregation controls.

    Constructing the same archived full model under an isolated CPU stream
    makes all retained common parameters identical for a given seed. Removed
    components are actually deregistered; C's replacement gets a separate stream.
    """

    def __init__(
        self,
        configuration: str,
        seed: int,
        pretrained: bool = True,
        *,
        num_slices_per_plane: int = 24,
        embed_dim: int = 384,
        num_heads: int = 6,
        num_layers: int = 3,
        feedforward_dim: int = 1536,
        dropout: float = 0.1,
        capacity_hidden_dim: int = 2306,
    ):
        if configuration not in R2_CONFIGURATIONS[1:]:
            raise ValueError("TriMIL configuration must be T11, M, T00 or C")
        with _cpu_initialization(seed):
            super().__init__(
                num_classes=2,
                in_chans=1,
                pretrained=pretrained,
                num_slices_per_plane=num_slices_per_plane,
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_layers=num_layers,
                feedforward_dim=feedforward_dim,
                dropout=dropout,
                ablation="full",
            )
        self.r2_configuration = configuration
        self.r2_seed = int(seed)
        self._backbone_frozen = False
        if configuration != "T11":
            self.position_embedding = None
            self.plane_embedding = None
        if configuration in {"M", "C"}:
            self.cls_token = None
            if configuration == "M":
                self.sequence_encoder = nn.Identity()
            else:
                with _cpu_initialization(seed + 104729):
                    self.sequence_encoder = nn.Sequential(
                        *(
                            TokenResidualMLP(embed_dim, capacity_hidden_dim, dropout)
                            for _ in range(num_layers)
                        )
                    )
        self.variant = "aiim_r2_" + configuration
        self.ablation_config = {
            "configuration": configuration,
            "plane_axes": self.plane_axes,
            "plane_order": ("Z", "Y", "X"),
            "num_slices_per_plane": self.num_slices_per_plane,
            "num_instances": 3 * self.num_slices_per_plane,
            "neighbor_offsets": (-1, 0, 1),
            "aggregation": {
                "T11": "cls_transformer",
                "T00": "cls_transformer",
                "M": "clean_mean",
                "C": "tokenwise_residual_mlp_then_mean",
            }[configuration],
            "position_embedding": self.position_embedding is not None,
            "plane_embedding": self.plane_embedding is not None,
            "capacity_hidden_dim": capacity_hidden_dim if configuration == "C" else None,
            "initialization": "shared_archived_full_construction; C independent stream",
        }

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        return self.backbone.parameters()

    def set_backbone_frozen(self, frozen: bool) -> None:
        self._backbone_frozen = bool(frozen)
        super().set_backbone_trainable(not self._backbone_frozen)
        self.backbone.train(self.training and not self._backbone_frozen)

    def set_backbone_trainable(self, trainable: bool) -> None:
        self.set_backbone_frozen(not trainable)

    def train(self, mode: bool = True) -> R2TriPlanarClassifier:
        super().train(mode)
        if self._backbone_frozen:
            self.backbone.eval()
        return self

    def common_parameter_fingerprints(self) -> dict[str, str]:
        return {
            name: _fingerprint(getattr(self, name).named_parameters())
            for name in ("backbone", "projection", "sequence_norm", "classifier")
        }

    def aggregation_parameter_count(self) -> int:
        parameters = list(self.sequence_encoder.parameters())
        if self.cls_token is not None:
            parameters.append(self.cls_token)
        return sum(parameter.numel() for parameter in parameters)

    def encode_features(self, volume: torch.Tensor) -> torch.Tensor:
        """Return the pre-projection [B, 3, 24, 768] features."""
        return torch.stack(
            [self._encode_plane(volume, axis) for axis in self.plane_axes], dim=1
        )

    def _aggregate_triplanar_features(self, features: torch.Tensor) -> torch.Tensor:
        if self.r2_configuration in {"T11", "T00"}:
            return super()._aggregate_triplanar_features(features)
        expected = (3, self.num_slices_per_plane, self.feature_dim)
        if features.ndim != 4 or tuple(features.shape[1:]) != expected:
            raise ValueError(f"Expected [B, {expected}], got {tuple(features.shape)}.")
        tokens = self.projection(features).flatten(1, 2)
        return self.sequence_norm(self.sequence_encoder(tokens).mean(dim=1))

    def classify_features(self, features: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._aggregate_triplanar_features(features))

    def forward(self, volume: torch.Tensor) -> torch.Tensor:
        return self.classify_features(self.encode_features(volume))


def build_r2_model(
    configuration: str, seed: int, pretrained: bool = True
) -> nn.Module:
    """Build a fresh CPU model; never load a historical study checkpoint."""
    if configuration not in R2_CONFIGURATIONS:
        raise ValueError("configuration must be one of R, T11, M, T00, C")
    if configuration == "R":
        return R2R3DClassifier(seed=seed, pretrained=pretrained)
    return R2TriPlanarClassifier(
        configuration=configuration, seed=seed, pretrained=pretrained
    )
