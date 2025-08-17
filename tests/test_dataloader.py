from src.data.dataloader import get_dataloaders
from src.utils.config import load_config

def test_dataloader_shapes():
    config = load_config("configs/config.yaml")
    train_loader, test_loader = get_dataloaders(config)
    x, y = next(iter(train_loader))
    assert x.shape[0] == config['data']['batch_size']
    assert x.shape[1] == 3  # RGB channels
    assert y.shape[0] == config['data']['batch_size']