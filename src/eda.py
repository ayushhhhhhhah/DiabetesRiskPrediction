import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("../dataset/diabetes_prediction_dataset.csv")

sns.histplot(data=data,x="age",bins=30)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of patients")

plt.show()

sns.countplot(data=data,x="gender")

plt.title("Gender Distribution")
plt.xlabel("Gender")
plt.ylabel("Count")

plt.show()

sns.barplot(data=data, x="gender", y="bmi")

plt.title("Average BMI by Gender")
plt.xlabel("Gender")
plt.ylabel("Average BMI")

plt.show()

sns.boxplot(data=data, y="bmi")

plt.title("BMI Outlier Detection")
plt.ylabel("BMI")

plt.show()