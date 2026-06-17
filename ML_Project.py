import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Generate Synthetic Student Data
np.random.seed(42)
n_students = 300

study_hours = np.random.uniform(1.0, 10.0, n_students)
attendance = np.random.uniform(50.0, 100.0, n_students)

# Simple logic for passing: combination of study hours and attendance
# Adding some random noise to make it realistic
passing_chance = 0.4 * study_hours + 0.6 * (attendance / 10) + np.random.normal(0, 1, n_students)
passed = [1 if score > 6.5 else 0 for score in passing_chance]

# Create DataFrame
student_data = pd.DataFrame({
    'Study_Hours': np.round(study_hours, 1),
    'Attendance_Percentage': np.round(attendance, 1),
    'Passed': passed
})

# Save the dataset to CSV
student_data.to_csv('student_performance_data.csv', index=False)
print("Success: 'student_performance_data.csv' has been generated.")

# 2. Split Data into Features (X) and Target (y)
X = student_data[['Study_Hours', 'Attendance_Percentage']]
y = student_data['Passed']

# 80% training data and 20% testing data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Initialize and Train the Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 4. Make Predictions and Evaluate Model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("\n--- Machine Learning Model Trained ---")
print(f"Model Accuracy on Test Data: {accuracy * 100:.2f}%")

# Test with new manual inputs
# Student 1: 2 hours study, 55% attendance (Likely to Fail)
# Student 2: 8 hours study, 95% attendance (Likely to Pass)
sample_students = pd.DataFrame([[2.0, 55.0], [8.0, 95.0]], columns=['Study_Hours', 'Attendance_Percentage'])
predictions = model.predict(sample_students)

print("\n--- Making Predictions for New Sample Students ---")
print(f"Student 1 (2 Hours Study, 55% Attendance) -> Predicted Status: {'Passed' if predictions[0] == 1 else 'Failed'}")
print(f"Student 2 (8 Hours Study, 95% Attendance) -> Predicted Status: {'Passed' if predictions[1] == 1 else 'Failed'}")