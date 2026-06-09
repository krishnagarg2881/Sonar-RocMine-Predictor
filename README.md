# 🚀 Sonar Rock vs Mine Prediction using Machine Learning

## 📌 Project Overview

This project is an end-to-end Machine Learning application that predicts whether an underwater object detected by SONAR is a **Rock** or a **Mine**.

The model is trained on the famous **UCI Sonar Dataset**, which contains 60 numerical features representing sonar signal strengths.

---

# 🛠️ Technology Stack

| Technology | Purpose |
|-----------|----------|
| Python | Programming Language |
| Pandas | Data Loading and Processing |
| NumPy | Numerical Computation |
| Scikit-Learn | Machine Learning Algorithms |
| StandardScaler | Feature Scaling |
| Logistic Regression | Classification Model |
| Streamlit | Web Application |
| Pickle | Model Serialization |
| VS Code | Development Environment |
| Git & GitHub | Version Control |

---

# 📂 Project Structure

```text
Sonar-RockMine-Model/
│
├── data/
│     └── sonar_data.csv
│
├── models/
│     └── sonar_model.pkl
│
├── src/
│     ├── train_model.py
│     ├── predict.py
│     └── app.py
│
├── requirements.txt
├── README.md
└── venv/
```

---

# 🔄 Machine Learning Workflow

```text
                SONAR DATASET
                       |
                       |
                       V
              Data Preprocessing
                       |
                       |
                       V
              Train-Test Split
                       |
                       |
                       V
          Compare Multiple Models
       (LR, SVM, DT, Random Forest)
                       |
                       |
                       V
           StandardScaler Pipeline
                       |
                       |
                       V
         Logistic Regression Model
                       |
                       |
                       V
              Model Evaluation
       (Accuracy + Confusion Matrix)
                       |
                       |
                       V
                Save Model
              (sonar_model.pkl)
                       |
                       |
                       V
              Streamlit Web App
                       |
                       |
                       V
                 Final Prediction
               Rock       Mine
```

---

# 🤖 Machine Learning Algorithms Used

- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest

The final deployed model uses:

**StandardScaler + Logistic Regression Pipeline**

---

# 📊 Model Evaluation

Evaluation Metrics:

- Training Accuracy
- Testing Accuracy
- Confusion Matrix

Example Output:

```text
Training Accuracy : 85.54 %

Testing Accuracy : 83.33 %

Confusion Matrix

[[18  3]
 [ 4 17]]
```

---

# ▶️ How to Run the Project

## Step 1

Create Virtual Environment

```bash
python -m venv venv
```

Activate Environment

### Windows

```bash
venv\Scripts\activate
```

---

## Step 2

Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 3

Train Model

```bash
cd src

python train_model.py
```

---

## Step 4

Run Streamlit Application

```bash
python -m streamlit run app.py
```

---

# 📈 Features

- Data Preprocessing
- Feature Scaling
- Multiple Model Comparison
- Logistic Regression Pipeline
- Confusion Matrix
- Model Serialization
- Streamlit User Interface
- End-to-End Machine Learning Workflow

---

# 🎯 Future Improvements

- Hyperparameter Tuning
- Cross Validation
- ROC Curve
- Precision & Recall
- Model Deployment on Cloud
- Docker Support

---

# 💼 Interview Explanation

This project predicts whether an underwater object is a Rock or a Mine using Machine Learning.

The dataset contains 60 sonar signal features. Data preprocessing and feature scaling are performed using Pandas and StandardScaler. Multiple algorithms were compared, including Logistic Regression, SVM, Decision Tree, and Random Forest. After evaluation, a Logistic Regression Pipeline was selected as the final model. The trained model was saved using Pickle and deployed through a Streamlit web application for real-time prediction.

---

# 📚 Dataset

UCI Machine Learning Repository

**Connectionist Bench (Sonar, Mines vs Rocks)**

- Samples: 208
- Features: 60
- Classes:
  - Rock (R)
  - Mine (M)

---

# 👨‍💻 Author

Krishna

Machine Learning Project

Sonar Rock vs Mine Prediction
