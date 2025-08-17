import torch
from PIL import Image
from torchvision import transforms
from src.models.simple_cnn import SimpleCNN


def load_model(checkpoint_path, num_classes=10):
    model = SimpleCNN(num_classes=num_classes)
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model.eval() 
    return model

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

# 3. التنبؤ
def predict_image(image_path, model):
    img = Image.open(image_path).convert("RGB")
    img = transform(img).unsqueeze(0)  

    with torch.no_grad():
        output = model(img)
        _, predicted = output.max(1)

    classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

    return classes[predicted.item()]

if __name__ == "__main__":
    model = load_model("checkpoints/model_epoch_3_acc_71.98.pth")  
    result = predict_image("assets/images.jpg", model)
    print(f"The picture is {result}")