import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import os

class Trainer:
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = config['training']['device']
        self.model.to(self.device)

        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['lr'])
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config['scheduler']['step_size'],
            gamma=config['scheduler']['gamma']
        )

        self.writer = SummaryWriter(log_dir=config['training']['log_dir'])
        os.makedirs(config['training']['save_dir'], exist_ok=True)

    def train_epoch(self, dataloader, epoch):
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for i, (inputs, labels) in enumerate(dataloader):
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            if i % 100 == 0:
                print(f"Epoch {epoch}, Batch {i}, Loss: {loss.item():.4f}")

        acc = 100. * correct / total
        avg_loss = running_loss / len(dataloader)
        self.writer.add_scalar("Loss/train", avg_loss, epoch)
        self.writer.add_scalar("Accuracy/train", acc, epoch)
        print(f"Train Accuracy: {acc:.2f}%")

    def evaluate(self, dataloader, epoch):
        self.model.eval()
        correct = 0
        total = 0
        val_loss = 0.0

        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                val_loss += self.criterion(outputs, labels).item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()

        acc = 100. * correct / total
        val_loss /= len(dataloader)
        self.writer.add_scalar("Accuracy/val", acc, epoch)
        self.writer.add_scalar("Loss/val", val_loss, epoch)
        print(f"Validation Accuracy: {acc:.2f}%")

        return acc

    def save_checkpoint(self, epoch, acc):
        path = os.path.join(self.config['training']['save_dir'], f"model_epoch_{epoch}_acc_{acc:.2f}.pth")
        torch.save(self.model.state_dict(), path)
        print(f"Model saved to {path}")

    def fit(self, train_loader, val_loader):
        best_acc = 0
        for epoch in range(self.config['training']['epochs']):
            self.train_epoch(train_loader, epoch)
            val_acc = self.evaluate(val_loader, epoch)
            self.scheduler.step()

            if val_acc > best_acc:
                best_acc = val_acc
                self.save_checkpoint(epoch, val_acc)

        self.writer.close()