import pytest
import torch
from src.models.simple_cnn import SimpleCNN

def test_model_output_shape():
    model = SimpleCNN(num_classes=10)
    x = torch.randn(1, 3, 32, 32)
    out = model(x)
    assert out.shape == (1, 10)