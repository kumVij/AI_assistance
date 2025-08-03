# generate_product_embeddings.py
import os
import json
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np

image_folder = './product_images'
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

filenames = []
embeddings = []

for fname in os.listdir(image_folder):
    if fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        path = os.path.join(image_folder, fname)
        image = Image.open(path).convert("RGB")
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            img_emb = model.get_image_features(**inputs)
        img_emb = img_emb / img_emb.norm()  # Normalize
        embeddings.append(img_emb.squeeze().tolist())
        filenames.append(fname)

with open("product_embeddings.json", "w") as f:
    json.dump({"filenames": filenames, "embeddings": embeddings}, f)

print("✅ Embeddings generated for:", filenames)
print("✅ Embeddings saved to product_embeddings.json")