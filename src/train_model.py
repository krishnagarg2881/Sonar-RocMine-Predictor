import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

# ==========================
# Load Dataset
# ==========================

data = pd.read_csv("../data/sonar_data.csv", header=None)

print("Dataset Shape :", data.shape)

# ==========================
# Features and Target
# ==========================

X = data.drop(columns=[60])
Y = data[60]

# ==========================
# Train Test Split
# ==========================

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)

# ==========================
# Compare Multiple Models
# ==========================

print()
print("Model Comparison")
print("---------------------------")

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(max_iter=1000))
    ]),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC())
    ]),

    "Decision Tree": DecisionTreeClassifier(),

    "Random Forest": RandomForestClassifier(random_state=2)

}

for name, ml_model in models.items():

    ml_model.fit(X_train, Y_train)

    prediction = ml_model.predict(X_test)

    accuracy = accuracy_score(Y_test, prediction)

    print(name, ":", round(accuracy * 100, 2), "%")

# ==========================
# Final Model
# ==========================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train

model.fit(X_train, Y_train)

# ==========================
# Prediction
# ==========================

train_prediction = model.predict(X_train)
test_prediction = model.predict(X_test)

# ==========================
# Accuracy
# ==========================

train_accuracy = accuracy_score(Y_train, train_prediction)
test_accuracy = accuracy_score(Y_test, test_prediction)

print()
print("Final Logistic Regression Model")
print("--------------------------------")

print("Training Accuracy :", round(train_accuracy * 100, 2), "%")
print("Testing Accuracy  :", round(test_accuracy * 100, 2), "%")

# ==========================
# Confusion Matrix
# ==========================

cm = confusion_matrix(Y_test, test_prediction)

print()
print("Confusion Matrix")
print(cm)

# ==========================
# Save Model
# ==========================

pickle.dump(model, open("../models/sonar_model.pkl", "wb"))

print()
print("Model Saved Successfully!")