from flask import Flask, request, jsonify
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel
import numpy as np
import json
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load CLIP model and processor
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# Load precomputed product embeddings
try:
    with open("product_embeddings.json", "r") as f:
        data = json.load(f)
        image_filenames = data["filenames"]
        embeddings = np.array(data["embeddings"])
        print("✅ Loaded product embeddings")
except Exception as e:
    print(f"❌ Failed to load embeddings: {e}")
    image_filenames = []
    embeddings = np.array([])

@app.route('/api/clip-match', methods=['POST'])
def clip_match():
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400

        image = request.files['image']
        image = Image.open(image.stream).convert('RGB')

        # Generate feature for uploaded image
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            image_features = model.get_image_features(**inputs)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        # Check embeddings are loaded
        if embeddings.shape[0] == 0:
            return jsonify({'error': 'No embeddings available'}), 500

        # Calculate cosine similarity
        sims = cosine_similarity(image_features.numpy(), embeddings)[0]
        top_indices = sims.argsort()[-5:][::-1]
        matches = [image_filenames[idx] for idx in top_indices]

        return jsonify({'matches': matches})

    except Exception as e:
        print(f"[🔥 ERROR] {e}")
        return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    app.run(port=7000)
