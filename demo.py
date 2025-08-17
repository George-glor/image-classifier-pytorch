# demo.py
import gradio as gr
from inference import predict_image, load_model

model = load_model("checkpoints/model_epoch_3_acc_71.98.pth")

def classify_image(image):
    result = predict_image(image, model)
    return result

gr.Interface(
    fn=classify_image,
    inputs="image",
    outputs="text",
    title="PyClassify: تصنيف الصور بالذكاء الاصطناعي",
    description="أرسل صورة من CIFAR-10 (مثل: طائرة، قط، شاحنة) وسيُخبرك ما هي!"
).launch()