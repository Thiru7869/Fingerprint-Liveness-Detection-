"""Unit tests for src/inference.py (TESTING_STRATEGY.md section 4)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from src.inference import InferenceError, decide, predict, predict_image, score_dataset, score_image
from src.model import build_model


@pytest.fixture(scope="module")
def model():
    m = build_model(pretrained=False)
    m.eval()
    return m


def _make_placeholder_image(path: Path, color: tuple[int, int, int] = (128, 64, 200)) -> None:
    Image.new("RGB", (50, 50), color=color).save(path)


def test_score_image_returns_value_in_unit_interval(model):
    image = Image.new("RGB", (50, 50), color=(128, 64, 200))
    score = score_image(model, image, image_size=64, device=torch.device("cpu"))

    assert 0.0 <= score <= 1.0


def test_score_image_is_deterministic_across_repeated_calls(model):
    image = Image.new("RGB", (50, 50), color=(10, 200, 30))

    first = score_image(model, image, image_size=64, device=torch.device("cpu"))
    second = score_image(model, image, image_size=64, device=torch.device("cpu"))

    assert first == second


def test_decide_boundary_is_inclusive_of_live():
    assert decide(score=0.5, threshold=0.5) == "live"
    assert decide(score=0.49999, threshold=0.5) == "spoof"
    assert decide(score=0.50001, threshold=0.5) == "live"


def test_predict_raises_inference_error_when_threshold_is_none(model, tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    _make_placeholder_image(image_path)

    with pytest.raises(InferenceError, match="calibrated threshold"):
        predict(model, image_path, threshold=None, image_size=64, device=torch.device("cpu"))


def test_predict_returns_consistent_label_confidence_and_positive_latency(model, tmp_path: Path):
    image_path = tmp_path / "image.jpg"
    _make_placeholder_image(image_path)

    result = predict(model, image_path, threshold=0.5, image_size=64, device=torch.device("cpu"))

    assert result.label in ("live", "spoof")
    assert 0.0 <= result.score <= 1.0
    assert 0.0 <= result.confidence <= 1.0
    assert result.latency_ms > 0.0
    if result.label == "live":
        assert result.confidence == pytest.approx(result.score)
    else:
        assert result.confidence == pytest.approx(1.0 - result.score)


def test_predict_image_raises_inference_error_when_threshold_is_none(model):
    image = Image.new("RGB", (50, 50), color=(128, 64, 200))

    with pytest.raises(InferenceError, match="calibrated threshold"):
        predict_image(model, image, threshold=None, image_size=64, device=torch.device("cpu"))


def test_predict_image_matches_predict_for_the_same_bytes(model, tmp_path: Path):
    """predict_image() (in-memory) and predict() (file path) must agree on the same image content."""
    image_path = tmp_path / "image.jpg"
    _make_placeholder_image(image_path, color=(90, 150, 40))

    from_path = predict(model, image_path, threshold=0.5, image_size=64, device=torch.device("cpu"))
    with Image.open(image_path) as image:
        from_memory = predict_image(model, image, threshold=0.5, image_size=64, device=torch.device("cpu"))

    assert from_memory.label == from_path.label
    assert from_memory.score == pytest.approx(from_path.score)
    assert from_memory.confidence == pytest.approx(from_path.confidence)
    assert from_memory.latency_ms > 0.0


def test_score_dataset_matches_individual_score_image_calls(model, tmp_path: Path):
    paths = []
    for i in range(4):
        path = tmp_path / f"image_{i}.jpg"
        _make_placeholder_image(path, color=(i * 50, i * 30, i * 10))
        paths.append(path)

    batch_scores = score_dataset(model, paths, image_size=64, device=torch.device("cpu"))

    individual_scores = [
        score_image(model, Image.open(p), image_size=64, device=torch.device("cpu")) for p in paths
    ]

    assert len(batch_scores) == 4
    for batch_score, individual_score in zip(batch_scores, individual_scores):
        assert batch_score == pytest.approx(individual_score)
