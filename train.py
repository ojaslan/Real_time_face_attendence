import os
import cv2
import pickle
import numpy as np
from uniface.detection import RetinaFace

DATA_PATH = "data"
ENCODING_FILE = "encodings.pkl"

detector = RetinaFace()

def get_embedding(face_img):
    face_img = cv2.resize(face_img, (160, 160))
    gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)

    # Histogram features
    hist = cv2.calcHist([gray], [0], None, [128], [0, 256])
    hist = cv2.normalize(hist, hist).flatten()

    # Edge features
    edges = cv2.Canny(gray, 100, 200)
    edge_hist = cv2.calcHist([edges], [0], None, [64], [0, 256])
    edge_hist = cv2.normalize(edge_hist, edge_hist).flatten()

    embedding = np.concatenate([hist, edge_hist])
    return embedding


print("Training Started...\n")

encodings = {}

for person_name in os.listdir(DATA_PATH):
    person_folder = os.path.join(DATA_PATH, person_name)

    if not os.path.isdir(person_folder):
        continue

    print(f"Processing {person_name}...")

    embeddings = []

    for img_name in os.listdir(person_folder):
        img_path = os.path.join(person_folder, img_name)
        image = cv2.imread(img_path)

        if image is None:
            continue

        faces = detector.detect(image)

        if len(faces) == 0:
            continue

        x1, y1, x2, y2 = map(int, faces[0].bbox)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = max(0, x2), max(0, y2)

        face = image[y1:y2, x1:x2]

        if face.size == 0:
            continue

        embedding = get_embedding(face)
        embeddings.append(embedding)

    if len(embeddings) > 0:
        encodings[person_name] = np.mean(embeddings, axis=0)

with open(ENCODING_FILE, "wb") as f:
    pickle.dump(encodings, f)

print("\nTraining Complete ✅")
