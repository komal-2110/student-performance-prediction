import pandas as pd

# Load dataset
data = pd.read_csv("dataset/StudentPerformanceFactors.csv")

# Fill missing values
data["Teacher_Quality"] = data["Teacher_Quality"].fillna(data["Teacher_Quality"].mode()[0])
data["Parental_Education_Level"] = data["Parental_Education_Level"].fillna(data["Parental_Education_Level"].mode()[0])
data["Distance_from_Home"] = data["Distance_from_Home"].fillna(data["Distance_from_Home"].mode()[0])

print("Missing Values After Cleaning:")
print(data.isnull().sum())

# Save cleaned dataset
data.to_csv("dataset/cleaned_student_data.csv", index=False)

print("\n✅ Cleaned dataset saved successfully!")