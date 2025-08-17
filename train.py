# train.py
import yaml
from src.models.simple_cnn import SimpleCNN
from src.data.dataloader import get_dataloaders
from src.engine.trainer import Trainer
from src.utils.config import load_config

def main():
    config = load_config("configs/config.yaml")
    model = SimpleCNN(num_classes=config['model']['num_classes'])
    train_loader, val_loader = get_dataloaders(config)
    trainer = Trainer(model, config)
    trainer.fit(train_loader, val_loader)

if __name__ == "__main__":
    main()