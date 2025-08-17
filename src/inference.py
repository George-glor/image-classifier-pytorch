import torch
from PIL import Image
from torchvision import transforms
from src.models.simple_cnn import SimpleCNN

def load_model(checkpoint_path, num_classes=10):
    model = SimpleCNN(num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval()
    return model

def predict_image(model, image_path, device='cpu'):
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    img = Image.open(image_path).convert('RGB')
    img = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img)
        _, predicted = output.max(1)
    return predicted.item()