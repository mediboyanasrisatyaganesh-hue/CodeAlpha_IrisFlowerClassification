# Iris Flower Classification using Machine Learning
# Data Science Project using Scikit-learn

# Import required libraries
import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------------------------------
# STEP 1: Load Iris Dataset
# ---------------------------------------------------

iris = load_iris()

# Create DataFrame
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column
df['species'] = iris.target

# Convert target numbers to flower names
df['species'] = df['species'].map({
    0: 'setosa',
    1: 'versicolor',
    2: 'virginica'
})

# Display first 5 rows
print("First 5 Rows of Dataset:\n")
print(df.head())

# ---------------------------------------------------
# STEP 2: Prepare Input and Output Data
# ---------------------------------------------------

X = iris.data          # Features
y = iris.target        # Target labels

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# ---------------------------------------------------
# STEP 3: Train Machine Learning Model
# ---------------------------------------------------

model = RandomForestClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# ---------------------------------------------------
# STEP 4: Make Predictions
# ---------------------------------------------------

y_pred = model.predict(X_test)

# ---------------------------------------------------
# STEP 5: Evaluate Model Performance
# ---------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# ---------------------------------------------------
# STEP 6: Predict New Flower Species
# ---------------------------------------------------

# Example flower measurements:
# [sepal length, sepal width, petal length, petal width]

sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\nPredicted Flower Species:")
print(iris.target_names[prediction[0]])

# ---------------------------------------------------
# OPTIONAL: Save Dataset as CSV File
# ---------------------------------------------------

df.to_csv("iris_dataset.csv", index=False)

print("\nDataset saved as iris_dataset.csv")