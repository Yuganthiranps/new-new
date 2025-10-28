# Ex.No: 13 Learning – Use Supervised Learning  
### DATE: 28.10.2025                                                                           
### REGISTER NUMBER : 212223060313
### AIM: 
To write a program to train the classifier for Heart Disease Predictions
###  Algorithm: 

Algorithm: Random Forest Classifier

1.Start

2.Load Dataset – Import heart.csv and view the data.

3.Preprocess Data –

4.Split into features (X) and target (y).

5.Divide into training and testing sets (80:20).

6.Standardize the feature values.

7.Train Model – Fit the Random Forest Classifier on training data.

8.Predict Output – Use the trained model to predict heart disease on test data.

9.Evaluate Performance – Compute accuracy, confusion matrix, and classification report.

10.Predict New Input – Test with a new patient record to check prediction.

11.End

### Program:
```
# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report ```

# Load the dataset
data = pd.read_csv("heart.csv")

# Display first few rows
print("Dataset Preview:\n", data.head())

# Separate features and target
X = data.drop('target', axis=1)   # features
y = data['target']                # target column (1 = heart disease, 0 = no heart disease)

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize (scale) the data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Create and train the classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# Make predictions
y_pred = model.predict(X_test_scaled)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\nModel Evaluation:")
print("Accuracy:", accuracy)
print("\nConfusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Predict on a new sample (example input)
sample = [[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]]  # example input
sample_scaled = scaler.transform(sample)
prediction = model.predict(sample_scaled)
print("\nPrediction for new sample:", "Heart Disease" if prediction[0]==1 else "No Heart Disease")
```



### Output:

## Dataset Preview

| age | sex | cp | trestbps | chol | fbs | restecg | thalach | exang | oldpeak | slope | ca | thal | target |
|:---:|:---:|:--:|:---------:|:----:|:---:|:--------:|:--------:|:------:|:--------:|:------:|:--:|:----:|:-------:|
| 63 | 1 | 3 | 145 | 233 | 1 | 0 | 150 | 0 | 2.3 | 0 | 0 | 1 | 1 |
| 37 | 1 | 2 | 130 | 250 | 0 | 1 | 187 | 0 | 3.5 | 0 | 0 | 2 | 1 |
| 41 | 0 | 1 | 130 | 204 | 0 | 0 | 172 | 0 | 1.4 | 2 | 0 | 2 | 1 |
| 56 | 1 | 1 | 120 | 236 | 0 | 1 | 178 | 0 | 0.8 | 2 | 0 | 2 | 1 |
| 57 | 0 | 0 | 120 | 354 | 0 | 1 | 163 | 1 | 0.6 | 2 | 0 | 2 | 1 |

---

##  Model Evaluation Results

| Metric | Description | Score |
|:--------|:-------------|:------:|
| **Accuracy** | Overall correct predictions | **0.836 (≈84%)** |
| **Precision (Class 0)** | Correctly predicted negatives | 0.83 |
| **Recall (Class 0)** | Actual negatives correctly identified | 0.83 |
| **Precision (Class 1)** | Correctly predicted positives | 0.84 |
| **Recall (Class 1)** | Actual positives correctly identified | 0.84 |
| **F1-Score (Class 1)** | Harmonic mean of precision & recall | 0.84 |
| **Macro Avg** | Average performance across both classes | 0.84 |
| **Weighted Avg** | Weighted average by support | 0.84 |

---

##  Confusion Matrix

|               | Predicted: No Disease (0) | Predicted: Heart Disease (1) |
|:--------------|:--------------------------:|:-----------------------------:|
| **Actual: No Disease (0)** | 24 | 5 |
| **Actual: Heart Disease (1)** | 5 | 27 |



### Result:
Thus the system was trained successfully and the prediction was carried out
