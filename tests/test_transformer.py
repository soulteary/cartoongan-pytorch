"""CPU checks with synthetic input and local, randomly initialized weights."""
import numpy as np
import pytest
import torch
from PIL import Image
from torchvision.transforms import ToTensor

from network.Transformer import Transformer


@pytest.mark.parametrize("height,width", [(16, 16), (20, 24)])
def test_transformer_cpu(height, width):
    torch.manual_seed(42)
    model = Transformer().eval()
    rgb = Image.new("RGB", (width, height), color=(40, 70, 130))
    bgr = np.asarray(rgb)[:, :, [2, 1, 0]]
    batch = 2 * ToTensor()(bgr).unsqueeze(0) - 1
    with torch.inference_mode():
        result = model(batch)
    assert result.shape == (1, 3, height, width)
    assert torch.isfinite(result).all()
    assert result.abs().max() <= 1
