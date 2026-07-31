"""Unit tests for src/model.py (TESTING_STRATEGY.md section 4).

Uses pretrained=False throughout so tests are fast and do not require
network access — correctness here is about architecture shape and the
save/load contract, not ImageNet weight values.
"""

from __future__ import annotations

from pathlib import Path

import torch

from src.model import CLASS_MAPPING, ModelError, build_model, load_checkpoint, save_checkpoint

import pytest


def test_build_model_forward_pass_shape():
    model = build_model(pretrained=False)
    model.eval()

    dummy_input = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)

    assert output.shape == (1, 2)


def test_build_model_backbone_is_fully_trainable():
    model = build_model(pretrained=False)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_params = list(model.parameters())

    assert len(trainable_params) == len(total_params)


def test_save_and_load_checkpoint_round_trip_is_bit_identical(tmp_path: Path):
    model = build_model(pretrained=False)
    model.eval()

    checkpoint_path = tmp_path / "liveness_model.pth"
    save_checkpoint(model, checkpoint_path, image_size=224, epoch=5, val_loss=0.1234)

    loaded_model, metadata = load_checkpoint(checkpoint_path, device="cpu")

    dummy_input = torch.zeros(1, 3, 224, 224)
    with torch.no_grad():
        original_output = model(dummy_input)
        loaded_output = loaded_model(dummy_input)

    assert torch.equal(original_output, loaded_output)
    assert metadata.backbone == "mobilenet_v3_small"
    assert metadata.image_size == 224
    assert metadata.epoch == 5
    assert metadata.val_loss == pytest.approx(0.1234)
    assert metadata.class_mapping == CLASS_MAPPING


def test_load_checkpoint_missing_file_raises_model_error(tmp_path: Path):
    with pytest.raises(ModelError):
        load_checkpoint(tmp_path / "does_not_exist.pth")


def test_load_checkpoint_rejects_wrong_backbone(tmp_path: Path):
    model = build_model(pretrained=False)
    checkpoint_path = tmp_path / "bad_backbone.pth"

    checkpoint = {
        "state_dict": model.state_dict(),
        "backbone": "resnet18",
        "image_size": 224,
        "class_mapping": CLASS_MAPPING,
        "epoch": 0,
        "val_loss": 0.0,
    }
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ModelError):
        load_checkpoint(checkpoint_path)


def test_load_checkpoint_rejects_missing_required_key(tmp_path: Path):
    model = build_model(pretrained=False)
    checkpoint_path = tmp_path / "missing_key.pth"

    checkpoint = {
        "state_dict": model.state_dict(),
        "backbone": "mobilenet_v3_small",
        # "image_size" deliberately omitted
        "class_mapping": CLASS_MAPPING,
    }
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ModelError):
        load_checkpoint(checkpoint_path)
