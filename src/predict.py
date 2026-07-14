import pandas as pd
import joblib

# Load the trained model
model = joblib.load("model/student_model.pkl")

# Load the cleaned dataset
data = pd.read_csv("dataset/cleaned_student_data.csv")

# Convert categorical columns to numeric
for column in data.select_dtypes(include="object").columns:
    data[column] = data[column].astype("category").cat.codes

# Take the first student's data as an example
sample = data.drop("Exam_Score", axis=1).iloc[[0]]

# Predict the exam score
prediction = model.predict(sample)

print("Predicted Exam Score:", round(prediction[0], 2))