# Skin Disease Detection System

An AI-powered web application for detecting and classifying various skin diseases using Deep Learning and Computer Vision techniques. This project uses Convolutional Neural Networks (CNN) with transfer learning based on the MobileNetV2 architecture to analyze dermatological images and predict possible skin diseases with confidence scores.

The project is designed to assist users and healthcare professionals by providing fast preliminary diagnosis through an easy-to-use web interface.

---

# 📌 Features

- Deep Learning-based skin disease classification
- Multi-class disease prediction
- Image preprocessing and augmentation
- Transfer Learning using MobileNetV2
- Real-time prediction system
- User-friendly web interface
- Confidence score visualization
- Responsive frontend design
- Fast and lightweight model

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

(Classes may vary depending on dataset used.)

---

# 🛠️ Technologies Used

## Frontend
- HTML5
- CSS3
- JavaScript

## Backend
- Python
- Streamlit / Flask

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
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
├── templates/
│   └── index.html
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

## Step 2: Navigate to Project Folder

```bash
cd skin-disease-detection
```

## Step 3: Create Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux/Mac

```bash
python3 -m venv venv
source venv/bin/activate
```

---

# 📦 Install Dependencies

```bash
pip install -r requirements.txt
```

---

# ▶️ Run the Application

## For Streamlit

```bash
streamlit run app.py
```

## For Flask

```bash
python app.py
```

---

# 🧠 Model Architecture

The project uses:

- Convolutional Neural Network (CNN)
- Transfer Learning
- MobileNetV2 pretrained model

The model performs:

1. Image preprocessing
2. Feature extraction
3. Classification
4. Prediction generation

---

# 🖼️ Image Preprocessing

The uploaded skin image undergoes:

- Resizing
- Normalization
- Data augmentation
- Noise reduction

This improves model performance and accuracy.

---

# 📊 Model Performance

| Metric | Value |
|---|---|
| Training Accuracy | 85% – 92% |
| Validation Accuracy | 80% – 88% |
| Loss Optimization | Adam Optimizer |

Performance may vary depending on dataset size and training configuration.

---

# 🚀 Future Enhancements

- Mobile application integration
- Cloud deployment
- Real-time camera detection
- Doctor consultation system
- Medical report generation
- Disease severity analysis
- AI chatbot support

---

# 🎯 Objectives of the Project

- To develop a deep learning-based model for skin disease classification
- To implement transfer learning using MobileNetV2
- To achieve high accuracy in multi-class classification
- To design a user-friendly interface for real-time prediction
- To assist in early detection of skin diseases

---

# 💡 Motivation

The motivation behind this project is to provide accessible and affordable healthcare support using Artificial Intelligence. Many people do not have easy access to dermatologists, especially in rural regions. This system can help users get preliminary analysis quickly and efficiently.

---

# 📸 How It Works

1. User uploads a skin image
2. Image is preprocessed
3. Deep learning model analyzes the image
4. Disease is predicted
5. Confidence score is displayed

---

# 📈 Applications

- Healthcare assistance
- Dermatology support systems
- Medical research
- Telemedicine platforms
- AI-based diagnostic tools

---

# 🔒 Disclaimer

This project is developed for educational and research purposes only. It is not intended to replace professional medical diagnosis or treatment.

---

# 👨‍💻 Author

Aditya Raj  
Final Year B.Tech (ECE)

---

# 📄 License

This project is licensed under the MIT License.

---

# ⭐ Conclusion

This project demonstrates the power of Artificial Intelligence and Deep Learning in healthcare applications. By using CNN and MobileNetV2, the system can accurately classify multiple skin diseases and provide fast preliminary diagnosis through image analysis.

The proposed solution is efficient, scalable, and can be further enhanced for real-world medical applications.