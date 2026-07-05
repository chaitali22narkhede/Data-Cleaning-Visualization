import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("titanic.csv")

print("Original Shape:", df.shape)

# Missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# Drop Cabin column (too many missing values)
df.drop(columns=["Cabin"], inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

print("Cleaned Shape:", df.shape)

# Save cleaned data
df.to_csv("cleaned_titanic.csv", index=False)

# --------------------
# Visualization 1
# --------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)
plt.title("Survival Count")
plt.savefig("survival_count.png")
plt.close()

# --------------------
# Visualization 2
# --------------------
plt.figure(figsize=(6,4))
sns.histplot(df["Age"], bins=20)
plt.title("Age Distribution")
plt.savefig("age_distribution.png")
plt.close()

# --------------------
# Visualization 3
# --------------------
plt.figure(figsize=(6,4))
sns.countplot(x="Pclass", hue="Survived", data=df)
plt.title("Passenger Class vs Survival")
plt.savefig("class_survival.png")
plt.close()

# --------------------
# Visualization 4
# --------------------
plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("heatmap.png")
plt.close()

print("\nProject Completed Successfully!")
print("Generated:")
print("- cleaned_titanic.csv")
print("- survival_count.png")
print("- age_distribution.png")
print("- class_survival.png")
print("- heatmap.png")