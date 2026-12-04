"""Tests for CNN hardware-feasibility model construction."""

import pytest
import torch
from torch import nn

from malaria_detection.cnn.cnn_feasibility import (
    APPROVED_BACKBONES,
    CLASSIFIER_DROPOUT,
    STAGE1_LEARNING_RATE,
    STAGE2_LEARNING_RATE,
    WEIGHT_DECAY,
    build_stage1_model,
    build_stage1_optimizer,
    build_stage2_optimizer,
    prepare_stage2_model,
    train_stage1_batch,
)


@pytest.mark.parametrize("backbone", APPROVED_BACKBONES)
def test_build_stage1_model_has_one_logit_and_only_trainable_head(
    backbone: str,
) -> None:
    model = build_stage1_model(backbone, pretrained=False)

    output = model(torch.zeros(2, 3, 128, 128))
    trainable_parameters = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }

    assert output.shape == (2, 1)
    assert trainable_parameters
    if backbone == "efficientnet_b0":
        assert all(name.startswith("classifier.") for name in trainable_parameters)
        head = model.classifier
    else:
        assert all(name.startswith("fc.") for name in trainable_parameters)
        head = model.fc

    assert isinstance(head, nn.Sequential)
    assert isinstance(head[0], nn.Dropout)
    assert head[0].p == CLASSIFIER_DROPOUT
    assert isinstance(head[1], nn.Linear)
    assert head[1].out_features == 1
    assert head.training is True


def test_build_stage1_model_rejects_unknown_backbone() -> None:
    with pytest.raises(ValueError, match="Unsupported CNN backbone"):
        build_stage1_model("unapproved", pretrained=False)


def test_stage1_batch_updates_head_but_not_frozen_backbone() -> None:
    model = build_stage1_model("efficientnet_b0", pretrained=False)
    optimizer = build_stage1_optimizer(model)
    named_parameters = dict(model.named_parameters())
    frozen_name = next(
        name for name, parameter in named_parameters.items() if not parameter.requires_grad
    )
    trainable_name = next(
        name for name, parameter in named_parameters.items() if parameter.requires_grad
    )
    frozen_before = named_parameters[frozen_name].detach().clone()
    trainable_before = named_parameters[trainable_name].detach().clone()

    loss = train_stage1_batch(
        model,
        optimizer,
        torch.randn(2, 3, 128, 128),
        torch.tensor([[0.0], [1.0]]),
    )

    assert torch.isfinite(torch.tensor(loss))
    assert torch.equal(named_parameters[frozen_name], frozen_before)
    assert not torch.equal(named_parameters[trainable_name], trainable_before)
    assert all(
        parameter.grad is None
        for parameter in model.parameters()
        if not parameter.requires_grad
    )
    assert optimizer.param_groups[0]["lr"] == STAGE1_LEARNING_RATE
    assert optimizer.param_groups[0]["weight_decay"] == WEIGHT_DECAY


def test_stage1_batch_rejects_target_shape_mismatch() -> None:
    model = build_stage1_model("efficientnet_b0", pretrained=False)
    optimizer = build_stage1_optimizer(model)

    with pytest.raises(ValueError, match="targets must have the same shape"):
        train_stage1_batch(
            model,
            optimizer,
            torch.randn(2, 3, 128, 128),
            torch.tensor([0.0, 1.0]),
        )


@pytest.mark.parametrize("backbone", APPROVED_BACKBONES)
def test_prepare_stage2_unfreezes_final_stage_but_keeps_batch_norm_frozen(
    backbone: str,
) -> None:
    model = prepare_stage2_model(
        build_stage1_model(backbone, pretrained=False),
        backbone,
    )
    optimizer = build_stage2_optimizer(model)
    trainable_names = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }

    assert trainable_names
    if backbone == "efficientnet_b0":
        assert any(name.startswith("features.8.") for name in trainable_names)
        assert all(
            name.startswith(("features.8.", "classifier."))
            for name in trainable_names
        )
    else:
        assert any(name.startswith("layer4.") for name in trainable_names)
        assert all(name.startswith(("layer4.", "fc.")) for name in trainable_names)

    batch_norm_modules = [
        module
        for module in model.modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    ]
    assert batch_norm_modules
    assert all(module.training is False for module in batch_norm_modules)
    assert all(
        parameter.requires_grad is False
        for module in batch_norm_modules
        for parameter in module.parameters()
    )
    assert optimizer.param_groups[0]["lr"] == STAGE2_LEARNING_RATE
    assert optimizer.param_groups[0]["weight_decay"] == WEIGHT_DECAY
