import argparse
import requests
from io import BytesIO
from PIL import Image
import torch
from transformers import AutoImageProcessor, ViTForImageClassification

# python inference.py --image path or url
# python .\inference.py --image "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcRdkq2VZ-FTcOSVYa1_malzrlJTavIfBdUg_QKzxoSVIITUNdIDL-VuO9dsYxWjGzzb_7J_y-TM2Ak2UNtFB9xIfA"
# CLASSES = ['airplane','automobile','bird','cat','dog']  # 5 classes from CIFAR-10

# -------------------------
# Config
# -------------------------
MODEL_DIR = "checkpoints/deit_tiny_cifarmini"
USER_AGENT = "ViT-edu-script/1.0 (contact: ujjwal.mathur@materialkart.ai)"

# -------------------------
# Load model & processor
# -------------------------
processor = AutoImageProcessor.from_pretrained(MODEL_DIR)
model = ViTForImageClassification.from_pretrained(MODEL_DIR)
model.eval()

# -------------------------
# Load image (local or URL)
# -------------------------
def load_image(path_or_url: str) -> Image.Image:
    if path_or_url.startswith("http://") or path_or_url.startswith("https://"):
        headers = {"User-Agent": USER_AGENT}
        response = requests.get(path_or_url, headers=headers, timeout=10)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    else:
        return Image.open(path_or_url).convert("RGB")

# -------------------------
# Inference
# -------------------------
def predict(image_path: str):
    image = load_image(image_path)
    inputs = processor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        pred_id = logits.argmax(-1).item()

    return model.config.id2label[pred_id]

# -------------------------
# Main
# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned ViT")
    parser.add_argument("--image", type=str, required=True, help="Path or URL of the image")
    args = parser.parse_args()

    prediction = predict(args.image)
    print(f"Predicted class: {prediction}")
