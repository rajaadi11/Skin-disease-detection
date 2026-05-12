import tensorflow as tf
import numpy as np
import cv2
import os

# CONFIG

MODEL_PATH = r"E:\NIET\Final Year Project\model\skin_disease_model.h5"       # Or My_model.keras
IMAGE_PATH = "test.jpg"       # Single test image
IMG_SIZE = 224                # Must match your training config
DATASET_DIR = "dataset/train" # To auto-load class names


# LOAD MODEL

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!\n")


# LOAD CLASS NAMES

print("Loading class names...")
class_names = sorted(os.listdir(DATASET_DIR))
print(f"Total Classes: {len(class_names)}")
print("Classes:", class_names, "\n")


# PREPROCESS FUNCTION

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Image not found: {img_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype("float32") / 255.0
    return img


# PREDICT FUNCTION

def predict_image(img_path):
    img = preprocess_image(img_path)
    input_arr = np.expand_dims(img, axis=0)  # (1,224,224,3)

    preds = model.predict(input_arr)
    pred_idx = np.argmax(preds)
    confidence = float(np.max(preds))

    predicted_class = class_names[pred_idx]

    print("===================================")
    print(f"Image: {img_path}")
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence:.4f}")
    print("===================================")

    return predicted_class, confidence


# RUN PREDICTION

predict_image(IMAGE_PATH)
