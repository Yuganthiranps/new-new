# Ex.No: 10 Learning – Use Supervised Learning  
### DATE: 28.10.2025                                                                           
### REGISTER NUMBER : 212223060313
### AIM: 
To write a program to train the classifier for Heart Disease Predictions
###  Algorithm: 

Algorithm: Random Forest Classifier

Start

Load Dataset – Import heart.csv and view the data.

Preprocess Data –

Split into features (X) and target (y).

Divide into training and testing sets (80:20).

Standardize the feature values.

Train Model – Fit the Random Forest Classifier on training data.

Predict Output – Use the trained model to predict heart disease on test data.

Evaluate Performance – Compute accuracy, confusion matrix, and classification report.

Predict New Input – Test with a new patient record to check prediction.

End

### Program:

# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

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



### Output:

Dataset Preview:
    age  sex  cp  trestbps  chol  fbs  restecg  thalach  exang  oldpeak  slope  \
0   63    1   3       145   233    1        0      150      0      2.3      0   
1   37    1   2       130   250    0        1      187      0      3.5      0   
2   41    0   1       130   204    0        0      172      0      1.4      2   
3   56    1   1       120   236    0        1      178      0      0.8      2   
4   57    0   0       120   354    0        1      163      1      0.6      2   

   ca  thal  target  
0   0     1       1  
1   0     2       1  
2   0     2       1  
3   0     2       1  
4   0     2       1  

Model Evaluation:
Accuracy: 0.8360655737704918

Confusion Matrix:
 [[24  5]
 [ 5 27]]

Classification Report:
               precision    recall  f1-score   support

           0       0.83      0.83      0.83        29
           1       0.84      0.84      0.84        32

    accuracy                           0.84        61
   macro avg       0.84      0.84      0.84        61
weighted avg       0.84      0.84      0.84        61



### Result:
Thus the system was trained successfully and the prediction was carried out.
