"""CPU tests of the model contracts using synthetic tensors."""
from __future__ import annotations

import pytest
import torch
from torch import nn

from models import model as archived
from models.aiim_r2_models import R2TriPlanarClassifier, TokenResidualMLP, build_r2_model


class _StubConvNeXt(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(3, 8, 1), nn.BatchNorm2d(8), nn.GELU())
        self.classifier = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 2))

    def forward(self, image):
        return self.classifier(self.features(image).mean(dim=(-2, -1)))


class _StubR3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(3, 8, 3, padding=1), nn.BatchNorm3d(8))
        self.fc = nn.Linear(8, 400)

    def forward(self, image):
        return self.fc(self.stem(image).mean(dim=(-3, -2, -1)))


@pytest.fixture(autouse=True)
def _stub_encoders(monkeypatch):
    monkeypatch.setattr(archived.tv_models, "convnext_tiny", lambda **kwargs: _StubConvNeXt())
    monkeypatch.setattr(archived.tv_video, "r3d_18", lambda **kwargs: _StubR3D())


def _small(configuration, seed=42):
    return R2TriPlanarClassifier(
        configuration, seed, False, num_slices_per_plane=3,
        embed_dim=24, num_heads=6, num_layers=2, feedforward_dim=48,
        capacity_hidden_dim=64, dropout=0.0,
    )


@pytest.mark.parametrize("configuration", ("R", "T11", "M", "T00", "C"))
def test_output_shape_and_strict_reload(configuration):
    model = build_r2_model("R", 42, False) if configuration == "R" else _small(configuration)
    model.eval()
    image = torch.rand(2, 1, 6, 7, 8)
    with torch.no_grad():
        expected = model(image)
    assert expected.shape == (2, 2) and torch.isfinite(expected).all()
    clone = build_r2_model("R", 42, False) if configuration == "R" else _small(configuration)
    clone.load_state_dict(model.state_dict(), strict=True)
    clone.eval()
    with torch.no_grad():
        torch.testing.assert_close(expected, clone(image), rtol=0, atol=0)


def test_all_trimil_common_parameters_are_identical_and_caller_rng_unchanged():
    before = torch.random.get_rng_state().clone()
    models = [_small(configuration, 1234) for configuration in ("T11", "M", "T00", "C")]
    assert torch.equal(before, torch.random.get_rng_state())
    fingerprints = [model.common_parameter_fingerprints() for model in models]
    assert all(fingerprints[0] == fingerprint for fingerprint in fingerprints[1:])
    assert fingerprints[0] != _small("T11", 3407).common_parameter_fingerprints()


@pytest.mark.parametrize("configuration", ("M", "T00", "C"))
def test_no_embedding_parameters_remain_in_clean_controls(configuration):
    model = _small(configuration)
    keys = model.state_dict()
    assert "position_embedding" not in keys and "plane_embedding" not in keys
    if configuration in {"M", "C"}:
        assert "cls_token" not in keys
    if configuration == "M":
        assert not any(key.startswith("sequence_encoder.") for key in keys)
    if configuration == "C":
        assert not any(isinstance(module, nn.MultiheadAttention) for module in model.modules())


@pytest.mark.parametrize("configuration", ("R", "T11", "M", "T00", "C"))
def test_freezing_encoder_preserves_head_gradients_and_eval_mode(configuration):
    model = build_r2_model("R", 42, False) if configuration == "R" else _small(configuration)
    model.set_backbone_frozen(True)
    model.train()
    assert not any(parameter.requires_grad for parameter in model.encoder_parameters())
    encoder_ids = {id(parameter) for parameter in model.encoder_parameters()}
    assert all(parameter.requires_grad for parameter in model.parameters() if id(parameter) not in encoder_ids)
    assert not model.backbone.training
    if configuration == "R":
        assert model.backbone.fc.training and not model.backbone.stem[1].training
    model.set_backbone_frozen(False)
    assert model.backbone.training and all(parameter.requires_grad for parameter in model.parameters())
    groups = model.get_param_groups(1e-4, 0.05, 0.05)
    parameter_ids = [{id(parameter) for parameter in group["params"]} for group in groups]
    assert parameter_ids[0].isdisjoint(parameter_ids[1])
    assert parameter_ids[0] | parameter_ids[1] == {id(parameter) for parameter in model.parameters()}


@pytest.mark.parametrize("axis", (2, 3, 4))
def test_raw_instance_selection_and_normalization_match_archived_pipeline(axis):
    model = _small("M")
    volume = torch.arange(1 * 1 * 6 * 7 * 8, dtype=torch.float32).reshape(1, 1, 6, 7, 8)
    with torch.random.fork_rng(devices=[]):
        old = archived.ConvNeXtTriPlanar25DMILClassifier(
            num_classes=2, pretrained=False, num_slices_per_plane=3,
            embed_dim=24, num_heads=6, num_layers=2, feedforward_dim=48, dropout=0.0,
        )
    assert torch.equal(model._select_plane_instances(volume, axis), old._select_plane_instances(volume, axis))
    assert torch.equal(model.input_mean, old.input_mean)
    assert torch.equal(model.input_std, old.input_std)
    assert model.plane_axes == (4, 3, 2)


def test_capacity_control_matches_actual_transformer_aggregation_parameter_budget():
    attention = R2TriPlanarClassifier("T00", 42, False)
    capacity = R2TriPlanarClassifier("C", 42, False)
    assert attention.aggregation_parameter_count() == 5323776
    assert capacity.aggregation_parameter_count() == 5323398
    difference = abs(attention.aggregation_parameter_count() - capacity.aggregation_parameter_count())
    assert difference == 378
    assert difference / attention.aggregation_parameter_count() < 0.0001


def test_clean_mean_has_no_constant_embedding_offset():
    model = _small("M").eval()
    features = torch.randn(2, 3, 3, 8)
    expected = model.sequence_norm(model.projection(features).flatten(1, 2).mean(dim=1))
    with torch.no_grad():
        torch.testing.assert_close(model._aggregate_triplanar_features(features), expected, rtol=0, atol=0)


def test_capacity_map_is_tokenwise_and_permutation_equivariant():
    block = TokenResidualMLP(24, 64, 0.0).eval()
    tokens = torch.randn(2, 9, 24)
    permutation = torch.tensor([8, 0, 3, 7, 1, 6, 4, 2, 5])
    with torch.no_grad():
        torch.testing.assert_close(block(tokens[:, permutation]), block(tokens)[:, permutation])
        changed = tokens.clone()
        changed[:, 0] += 4
        torch.testing.assert_close(block(tokens)[:, 1:], block(changed)[:, 1:], rtol=0, atol=0)


def test_unknown_configuration_refused():
    with pytest.raises(ValueError, match="configuration"):
        build_r2_model("MeanPool", 42, False)
