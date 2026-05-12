# 🩺 Skin Disease Detection System

An AI-powered web application for detecting and classifying various skin diseases using Deep Learning and Computer Vision techniques. This project uses Convolutional Neural Networks (CNN) with transfer learning based on the MobileNetV2 architecture to analyze dermatological images and predict possible skin diseases with confidence scores.

The project is designed to assist users and healthcare professionals by providing fast preliminary diagnosis through an easy-to-use Streamlit web interface.

---

# 📌 Features

- Deep Learning-based skin disease classification
- Multi-class disease prediction
- Image preprocessing and augmentation
- Transfer Learning using MobileNetV2
- Real-time prediction system
- User-friendly Streamlit interface
- Confidence score visualization
- Fast and lightweight model
- Responsive and interactive UI

---

# 🩺 Supported Skin Diseases

The model can classify multiple skin diseases such as:

- Acne
- Eczema
- Psoriasis
- Vitiligo
- Skin Cancer
- Rosacea
- Warts
- Lupus
- Melanoma
- Fungal Infection
- Allergic Reactions
- Normal Skin

> Disease classes may vary depending on the dataset used for training.

---

# 🛠️ Technologies Used

## Frontend
- Streamlit

## Backend
- Python

## Deep Learning
- TensorFlow
- Keras
- CNN
- MobileNetV2

## Image Processing
- OpenCV
- NumPy
- Pillow

---

# 📂 Project Structure

```bash
Skin-Disease-Detection/
│
├── dataset/
│   ├── train/
│   ├── test/
│   └── validation/
│
├── model/
│   └── skin_disease_model.h5
│
├── app.py
├── train_model.py
├── predict.py
├── requirements.txt
└── README.md
```

---

# ⚙️ Installation

## Step 1: Clone the Repository

```bash
git clone https://github.com/your-username/skin-disease-detection.git
```

---

## Step 2: Navigate to Project Folder

```bash
cd skin-disease-detection
```

---

## Step 3: Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

# 📦 Install Required Libraries

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

After running the command, open the local URL displayed in the terminal.

---

# 🧠 Model Architecture

The project uses:

- Convolutional Neural Network (CNN)
- Transfer Learning
- MobileNetV2 Pretrained Model

### Workflow

1. Image Upload
2. Image Preprocessing
3. Feature Extraction
4. Disease Classification
5. Prediction Display

---

# 🖼️ Image Preprocessing

The uploaded skin image undergoes several preprocessing steps:

- Image Resizing
- Normalization
- Data Augmentation
- Noise Reduction

These techniques help improve model accuracy and performance.

---

# 📊 Model Performance

| Metric | Value |
|---|---|
| Training Accuracy | 85% – 92% |
| Validation Accuracy | 80% – 88% |
| Optimizer | Adam |
| Architecture | MobileNetV2 |

> Accuracy may vary depending on dataset quality and training configuration.

---

# 🚀 Future Enhancements

- Mobile Application Integration
- Cloud Deployment
- Real-Time Camera Detection
- Doctor Consultation Support
- Medical Report Generation
- Disease Severity Analysis
- AI Chatbot Integration

---

# 🎯 Objectives of the Project

- To develop a deep learning-based skin disease classification system
- To implement transfer learning using MobileNetV2
- To achieve high accuracy in multi-class prediction
- To create a user-friendly real-time prediction interface
- To assist in early detection of skin diseases

---

# 💡 Motivation

Skin diseases are among the most common health issues worldwide. Many people do not have easy access to dermatologists, especially in rural or underdeveloped regions.

This project aims to provide an AI-powered preliminary diagnostic system that can help users identify possible skin diseases quickly and efficiently.

---

# 📸 How It Works

1. User uploads a skin image
2. Image is preprocessed
3. CNN model analyzes the image
4. Disease prediction is generated
5. Confidence score is displayed

---

# 📈 Applications

- Healthcare Assistance
- Dermatology Support Systems
- Medical Research
- Telemedicine Platforms
- AI-based Diagnostic Systems

---

# 🔒 Disclaimer

This project is developed for educational and research purposes only. It should not be considered a replacement for professional medical advice or diagnosis.

---

# 👨‍💻 Author

**Aditya Raj**  
Final Year B.Tech (ECE)  
NIET, Greater Noida  
2026

---

# 📄 License

© 2026 Aditya Raj. All Rights Reserved.

---

# ⭐ Conclusion

This project demonstrates the potential of Artificial Intelligence and Deep Learning in healthcare applications. By leveraging CNN and MobileNetV2, the system can classify multiple skin diseases efficiently and provide quick preliminary diagnosis through image analysis.

The proposed solution is scalable, efficient, and can be extended further for real-world healthcare applications.