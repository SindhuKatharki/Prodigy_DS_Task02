import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("titanic.csv")

# EDA Info
print(df.info())
print(df.isnull().sum())
print(df.describe())

# Graph 1 - Survival Count
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.close()

# Graph 2 - Heatmap
numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10,6))
sns.heatmap(numeric_df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.close()

# Graph 3 - Boxplot
plt.figure(figsize=(6,4))
sns.boxplot(y=df["Age"])
plt.title("Age Distribution Boxplot")
plt.savefig("boxplot.png")
plt.close()

print("Task 02 Completed Successfully!")