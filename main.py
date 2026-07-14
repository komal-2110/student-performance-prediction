# Import the pandas library
import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/StudentPerformanceFactors.csv")

# Display the first 5 rows
print("===== FIRST 5 ROWS OF THE DATASET =====")
print(data.head())

# Display dataset information
print("\n===== DATASET INFORMATION =====")
print(data.info())

# Display the shape of the dataset
print("\n===== DATASET SHAPE =====")
print(data.shape)

# Display column names
print("\n===== COLUMN NAMES =====")
print(data.columns)

# Check for missing values
print("\n===== MISSING VALUES =====")
print(data.isnull().sum())