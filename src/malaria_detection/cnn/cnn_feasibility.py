"""Build CNN backbones shared by feasibility checks and production training."""

import torch
from torch import nn
from torchvision import models

APPROVED_BACKBONES: tuple[str, ...] = ("efficientnet_b0", "resnet50")
CLASSIFIER_DROPOUT = 0.3
STAGE1_LEARNING_RATE = 1e-3
STAGE2_LEARNING_RATE = 1e-5
WEIGHT_DECAY = 1e-4


def set_cnn_training_mode(
    model: nn.Module,
    backbone: str,
    stage: int,
) -> None:
    """Activate only modules permitted to train in the requested CNN stage."""
    if backbone == "efficientnet_b0":
        final_feature_stage = model.features[-1]
        head = model.classifier
    elif backbone == "resnet50":
        final_feature_stage = model.layer4
        head = model.fc
    else:
        approved = ", ".join(APPROVED_BACKBONES)
        raise ValueError(
            f"Unsupported CNN backbone {backbone!r}; expected one of: {approved}"
        )
    if stage not in (1, 2):
        raise ValueError("CNN training stage must be 1 or 2")

    model.eval()
    if stage == 2:
        final_feature_stage.train()
    head.train()
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def build_stage1_model(
    backbone: str,
    *,
    pretrained: bool = True,
) -> nn.Module:
    """Return an approved backbone with only its one-logit head trainable."""
    if backbone == "efficientnet_b0":
        weights = (
            models.EfficientNet_B0_Weights.IMAGENET1K_V1
            if pretrained
            else None
        )
        model = models.efficientnet_b0(weights=weights)
        input_features = model.classifier[-1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=CLASSIFIER_DROPOUT),
            nn.Linear(input_features, 1),
        )
        head = model.classifier
    elif backbone == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        model = models.resnet50(weights=weights)
        input_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=CLASSIFIER_DROPOUT),
            nn.Linear(input_features, 1),
        )
        head = model.fc
    else:
        approved = ", ".join(APPROVED_BACKBONES)
        raise ValueError(
            f"Unsupported CNN backbone {backbone!r}; expected one of: {approved}"
        )

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in head.parameters():
        parameter.requires_grad = True

    set_cnn_training_mode(model, backbone, stage=1)
    return model


def build_stage1_optimizer(model: nn.Module) -> torch.optim.AdamW:
    """Return the locked Stage-1 optimizer over trainable head parameters."""
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("Stage-1 model has no trainable parameters")
    return torch.optim.AdamW(
        trainable_parameters,
        lr=STAGE1_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def prepare_stage2_model(model: nn.Module, backbone: str) -> nn.Module:
    """Unfreeze only the final feature stage while keeping BatchNorm frozen."""
    if backbone == "efficientnet_b0":
        final_feature_stage = model.features[-1]
    elif backbone == "resnet50":
        final_feature_stage = model.layer4
    else:
        approved = ", ".join(APPROVED_BACKBONES)
        raise ValueError(
            f"Unsupported CNN backbone {backbone!r}; expected one of: {approved}"
        )

    for parameter in final_feature_stage.parameters():
        parameter.requires_grad = True
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad = False

    set_cnn_training_mode(model, backbone, stage=2)
    return model


def build_stage2_optimizer(model: nn.Module) -> torch.optim.AdamW:
    """Return the locked Stage-2 optimizer over the unfrozen parameters."""
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    if not trainable_parameters:
        raise ValueError("Stage-2 model has no trainable parameters")
    return torch.optim.AdamW(
        trainable_parameters,
        lr=STAGE2_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )


def train_stage1_batch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    inputs: torch.Tensor,
    targets: torch.Tensor,
) -> float:
    """Run one complete Stage-1 optimizer step and return its finite loss."""
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    if logits.shape != targets.shape:
        raise ValueError(
            "CNN targets must have the same shape as its one-logit output; "
            f"received logits {tuple(logits.shape)} and targets {tuple(targets.shape)}"
        )

    loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    if not bool(torch.isfinite(loss).detach().cpu()):
        raise FloatingPointError("CNN feasibility loss is not finite")
    loss.backward()
    optimizer.step()
    return float(loss.detach().cpu())
