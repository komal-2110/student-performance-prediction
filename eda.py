# import pandas as pd
# import matplotlib.pyplot as plt

# # Load dataset
# data = pd.read_csv("dataset/StudentPerformanceFactors.csv")

# # Histogram of Exam Scores
# plt.figure(figsize=(8,5))
# plt.hist(data["Exam_Score"], bins=20)
# plt.title("Distribution of Exam Scores")
# plt.xlabel("Exam Score")
# plt.ylabel("Number of Students")
# plt.grid(True)
# plt.show()

# # Scatter Plot: Hours Studied vs Exam Score
# plt.figure(figsize=(8,5))
# plt.scatter(data["Hours_Studied"], data["Exam_Score"])
# plt.title("Hours Studied vs Exam Score")
# plt.xlabel("Hours Studied")
# plt.ylabel("Exam Score")
# plt.grid(True)
# plt.show()


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset
data = pd.read_csv("dataset/StudentPerformanceFactors.csv")

# -------------------------
# Fill Missing Values
# -------------------------

data.fillna({
    "Teacher_Quality": data["Teacher_Quality"].mode()[0],
    "Parental_Education_Level": data["Parental_Education_Level"].mode()[0],
    "Distance_from_Home": data["Distance_from_Home"].mode()[0]
}, inplace=True)

# -------------------------
# Dataset Information
# -------------------------

print(data.head())
print(data.info())

# -------------------------
# Histogram
# -------------------------

plt.figure(figsize=(8,5))
plt.hist(data["Exam_Score"], bins=20)

plt.title("Distribution of Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Frequency")

plt.savefig("images/histogram.png")
plt.show()

# -------------------------
# Scatter Plot
# -------------------------

plt.figure(figsize=(8,5))

plt.scatter(data["Hours_Studied"], data["Exam_Score"])

plt.title("Hours Studied vs Exam Score")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")

plt.savefig("images/scatter.png")
plt.show()

# -------------------------
# Correlation Heatmap
# -------------------------

numeric_data = data.select_dtypes(include=["int64","float64"])

plt.figure(figsize=(10,8))

sns.heatmap(numeric_data.corr(),
            annot=True,
            cmap="coolwarm")

plt.title("Correlation Heatmap")

plt.savefig("images/heatmap.png")

plt.show()