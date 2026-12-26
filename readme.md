# ❤️ HeartCare AI – Heart Disease Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red)
![ML](https://img.shields.io/badge/Machine_Learning-KNN-green)
![Status](https://img.shields.io/badge/Status-Deployed-success)

## 🌐 Live Demo

🚀 **[Launch HeartCare AI](https://heartcare-ai-abhiss.streamlit.app/)**

## 📌 Project Overview

HeartCare AI is a machine learning web application designed to predict heart disease using patient health parameters.

The application uses the K-Nearest Neighbors (KNN) algorithm and provides an interactive medical dashboard built with Streamlit.

## ✨ Features

- Interactive patient input dashboard
- Heart disease prediction using KNN
- Model probability score
- Interactive gauge chart
- Donut chart visualization
- Probability comparison chart
- Patient health summary
- Downloadable CSV report
- Professional dark-themed interface
- Cloud deployment

## 🧠 Machine Learning Algorithm

### K-Nearest Neighbors (KNN)

KNN is a supervised machine learning algorithm that classifies new data based on the nearest training examples.

### Why KNN?

- Simple and easy to understand
- Suitable for classification problems
- No complex training process
- Supports probability prediction

## 📊 Input Parameters

| Parameter | Description |
|---|---|
| Age | Patient's age |
| Sex | Male or Female |
| Chest Pain Type | Type of chest pain |
| Resting BP | Resting blood pressure |
| Cholesterol | Cholesterol level |
| Fasting BS | Fasting blood sugar indicator |
| Resting ECG | Resting electrocardiogram result |
| Max HR | Maximum heart rate achieved |
| Exercise Angina | Exercise-induced angina |
| Oldpeak | ST depression |
| ST Slope | Slope of the ST segment |

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Streamlit | Frontend development |
| Scikit-learn | Machine learning |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Joblib | Model loading |
| Plotly | Interactive visualization |
| GitHub | Version control |

## 📂 Project Structure

```text
HeartCare-AI/
├── app.py
├── KNN_heart.pkl
├── scaler.pkl
├── columns.pkl
├── requirements.txt
└── README.md
```

## ⚙️ Installation

### Step 1: Clone the repository

```bash
git clone https://github.com/abhishekdaramoni-spec/HeartCare-AI.git
```

### Step 2: Open the project folder

```bash
cd HeartCare-AI
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the application

```bash
streamlit run app.py
```

## 🔄 Project Workflow

1. Enter patient health parameters.
2. Perform categorical feature encoding.
3. Match the training feature columns.
4. Apply feature scaling.
5. Pass the processed data to the KNN model.
6. Generate the prediction.
7. Display results and interactive visualizations.
8. Download the patient report.

## 📈 Model Output

| Class | Prediction |
|---|---|
| 0 | No heart disease predicted |
| 1 | Heart disease predicted |

The dashboard displays the predicted class and model probability score.

## 📊 Data Visualizations

- Gauge chart
- Donut chart
- Probability comparison bar chart
- Patient health metrics
- Patient summary table
  ## 📊 Model Performance

Five machine learning algorithms were evaluated.

| Model | Accuracy | F1 Score |
|---|---:|---:|
| **KNN** | **88.59%** | **89.86%** |
| Logistic Regression | 87.50% | 88.78% |
| Naive Bayes | 86.96% | 87.88% |
| SVM (RBF Kernel) | 86.41% | 88.04% |
| Decision Tree | 77.17% | 78.79% |

## 🏆 Best Model

- **Algorithm:** K-Nearest Neighbors (KNN)
- **Accuracy:** 88.59%
- **F1 Score:** 89.86%

KNN achieved the highest accuracy and F1 score
among the evaluated models and was selected
for the deployed application.


## ☁️ Deployment

The application is deployed using Streamlit Community Cloud.

**Live Application:**  
https://heartcare-ai-abhiss.streamlit.app/

## ⚠️ Disclaimer

This project is developed for educational purposes only.

Model predictions are not medical diagnoses or validated clinical risk estimates. The application should not replace professional medical advice.

## 👨‍💻 Author

**Abhishek Daramoni**

- GitHub: [abhishekdaramoni-spec](https://github.com/abhishekdaramoni-spec)
- Project: [HeartCare AI](https://github.com/abhishekdaramoni-spec/HeartCare-AI)

## ⭐ Support

If you find this project useful, please consider giving it a star on GitHub!
