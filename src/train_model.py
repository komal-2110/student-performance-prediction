import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_student_data.csv")

# Convert text columns into numbers
label_encoder = LabelEncoder()

for column in data.select_dtypes(include="object").columns:
    data[column] = label_encoder.fit_transform(data[column])

# Features (X) and Target (y)
X = data.drop("Exam_Score", axis=1)
y = data["Exam_Score"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Evaluation
print("\n===== MODEL PERFORMANCE =====")
print(f"R² Score: {r2_score(y_test, predictions):.4f}")
print(f"Mean Absolute Error: {mean_absolute_error(y_test, predictions):.4f}")
print(f"Mean Squared Error: {mean_squared_error(y_test, predictions):.4f}")

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/student_model.pkl")

print("\n✅ Model trained successfully!")
print("✅ Model saved as model/student_model.pkl")