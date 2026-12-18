from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from custom_cnn import CustomLeafCNN, count_parameters  # noqa: E402
from train import (  # noqa: E402
    ARCH_CHOICES,
    FocalLoss,
    apply_mixup,
    build_model,
    compute_class_weights,
    make_tf,
    predict,
)


@pytest.mark.parametrize("arch", ARCH_CHOICES)
def test_all_architectures_forward_shape(arch: str) -> None:
    model, head = build_model(arch, 93, pretrained=False)
    assert head is not None
    model.eval()
    batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (2, 93)
    assert torch.isfinite(logits).all()


def test_focal_loss_class_weights_and_mixup() -> None:
    weights = compute_class_weights(np.array([0, 0, 0, 1, 2]), num_classes=3)
    assert weights.shape == (3,)
    assert pytest.approx(float(weights.mean()), rel=1e-4) == 1.0
    assert weights[1] > weights[0]

    crit = FocalLoss(gamma=2.0, weight=weights, label_smoothing=0.1)
    logits = torch.randn(4, 3, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 0], dtype=torch.long)
    loss = crit(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None

    x = torch.randn(4, 3, 32, 32)
    mx, ya, yb, lam = apply_mixup(x, targets, alpha=0.2)
    assert mx.shape == x.shape
    assert ya.shape == targets.shape and yb.shape == targets.shape
    assert 0.0 <= lam <= 1.0


def test_strong_augmentations_and_tta_predict() -> None:
    tf = make_tf(224, train=True, strong_aug=True)
    sample = Image.new("RGB", (260, 260), color=(90, 150, 60))
    tensor = tf(sample)
    assert tensor.shape == (3, 224, 224)
    assert torch.isfinite(tensor).all()

    model = CustomLeafCNN(num_classes=4)
    ds = TensorDataset(torch.randn(3, 3, 224, 224), torch.tensor([0, 1, 2]))
    loader = DataLoader(ds, batch_size=2)
    logits, y = predict(model, loader, torch.device("cpu"), tta=True)
    assert logits.shape == (3, 4)
    assert list(y) == [0, 1, 2]


def test_custom_leaf_cnn_trains_one_step() -> None:
    model = CustomLeafCNN(num_classes=5)
    total, trainable = count_parameters(model)
    assert total > 500_000
    assert total == trainable

    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    x = torch.randn(4, 3, 224, 224)
    y = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()

    changed = any(not torch.equal(b, p.detach()) for b, p in zip(before, model.parameters()))
    assert changed


def test_custom_leaf_cnn_exports_to_onnx_accurately(tmp_path: Path) -> None:
    model = CustomLeafCNN(num_classes=10)
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    onnx_path = tmp_path / "custom.onnx"

    export_kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
    )
    try:
        torch.onnx.export(model, x, onnx_path, **export_kwargs, dynamo=False)
    except TypeError:
        torch.onnx.export(model, x, onnx_path, **export_kwargs)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_out = session.run(None, {"image": x.numpy()})[0]
    with torch.no_grad():
        torch_out = model(x).numpy()
    max_diff = float(np.abs(onnx_out - torch_out).max())
    assert max_diff < 1e-3
