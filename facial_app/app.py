from flask import Flask, request, jsonify, render_template
import os
import cv2
import numpy as np
import insightface
from insightface.app import FaceAnalysis

app = Flask(__name__)

# Initialize face detection (RetinaFace/SCRFD via buffalo_l) and recognition (Glint for CPU)
print("Loading models...")
# Using the pre-downloaded buffalo_l for robust detection
try:
    detector = FaceAnalysis(name="buffalo_l", providers=['CPUExecutionProvider'])
    detector.prepare(ctx_id=0, det_size=(640, 640))
except Exception as e:
    print(f"Error loading detector: {e}")

# If they have glintr100.onnx local file, we load it for recognition specifically
glint_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "glintr100.onnx")
recognizer = None
if os.path.exists(glint_path):
    print(f"Loading custom glint recognizer from {glint_path}")
    recognizer = insightface.model_zoo.get_model(glint_path, providers=['CPUExecutionProvider'])
    recognizer.prepare(ctx_id=0)

def get_face_embedding(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None
    faces = detector.get(img)
    if not faces:
        return None
    
    # Get largest face
    face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
    
    if recognizer is not None:
        # Use custom glint recognizer if available
        recognizer.get(img, face)
        return face.normed_embedding
    else:
        # Fallback to default
        return face.normed_embedding

def compute_similarity(emb1, emb2):
    return np.dot(emb1, emb2)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/one_to_one", methods=["POST"])
def one_to_one():
    data = request.json
    path1 = data.get('path1')
    path2 = data.get('path2')

    if not path1 or not path2:
         return jsonify({"error": "Paths cannot be empty"})

    if not os.path.exists(path1) or not os.path.exists(path2):
        return jsonify({"error": "One or both paths do not exist"})
    
    emb1 = get_face_embedding(path1)
    emb2 = get_face_embedding(path2)

    if emb1 is None or emb2 is None:
        return jsonify({"error": "Could not detect face in one or both images"})
    
    sim = compute_similarity(emb1, emb2)
    return jsonify({"result": "success", "similarity": float(sim)})

@app.route("/api/one_to_n", methods=["POST"])
def one_to_n():
    data = request.json
    single_path = data.get('single_path')
    dir_path = data.get('dir_path')
    
    if not single_path or not dir_path:
         return jsonify({"error": "Paths cannot be empty"})

    if not os.path.exists(single_path) or not os.path.exists(dir_path):
        return jsonify({"error": "Path or directory does not exist"})

    emb1 = get_face_embedding(single_path)
    if emb1 is None:
        return jsonify({"error": "Could not detect face in single image"})

    results = []
    
    if os.path.isdir(dir_path):
        for file in os.listdir(dir_path):
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                full_path = os.path.join(dir_path, file)
                emb2 = get_face_embedding(full_path)
                if emb2 is not None:
                    sim = compute_similarity(emb1, emb2)
                    results.append({"file": file, "path": full_path, "similarity": float(sim)})
    else:
        return jsonify({"error": "The given N images path is not a directory"})
    
    results.sort(key=lambda x: x['similarity'], reverse=True)
    return jsonify({"result": "success", "matches": results})

if __name__ == "__main__":
    print("Starting Facial Recognition App...")
    app.run(debug=True, port=5050)
