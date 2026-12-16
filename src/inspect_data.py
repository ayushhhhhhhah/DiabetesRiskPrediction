import pandas as pd
from matplotlib.colors import Normalize
from unicodedata import normalize

#Read data file which is in CSV format
data = pd.read_csv("../dataset/diabetes_prediction_dataset.csv")

#Display everything on the output rather than just display ...
pd.set_option("display.max_columns", None)

print("\nFirst 5 rows of dataset")
print(data.head())

print("\nPrint tail of dataset")
print(data.tail())

print("\nprint shape of dataset")
print(data.shape)

print("\nInformation of dataset")
print(data.info())

print("\nDescribe dataset")
print(data.describe())

print("\nCheck missing values")
print(data.isnull().sum())

print("\nCheck Duplicate values")
print(data.duplicated().sum())

print("\nDiabetes data distribution")
print(data["diabetes"].value_counts())

print("\nDiabetes data distribution percentage")
print(data["diabetes"].value_counts(normalize=True)*100)

##########################EDA############################

print("\nData type of dataset")
print(data.dtypes)

print("\nGender Distribution")
print(data["gender"].value_counts())

print("\nSmoking history Distribution:")
print(data["smoking_history"].value_counts())

print("\nNumerical Columns")
print(data.describe())

duplicate_count = data.duplicated().sum()
duplicate_percentage = (duplicate_count / len(data)) * 100

print("\nNumber of duplicate values")
print(duplicate_count)
print("\nPercentage of duplicate values")
print(duplicate_percentage)

print("\nBefore removing duplicate values", data.shape)

data = data.drop_duplicates()
print("\nAfter removing duplicate values", data.shape)
print("Remining duplicate values",data.duplicated().sum())

data_encoded = pd.get_dummies(
    data,
    columns=["gender", "smoking_history"],
    dtype=int
)

print("\nAfter encoding the data and replacing alphabets with digits for training model")
print(data_encoded.head())

print("Original shape:", data.shape)
print("Encoded shape:", data_encoded.shape)

print("\nNew columns:")
print(data_encoded.columns)

Q1 = data["bmi"].quantile(0.25)
Q2 = data["bmi"].quantile(0.50)
Q3 = data["bmi"].quantile(0.75)

IQR = Q3 - Q1

print("\nQ1:", Q1)
print("\nQ2:", Q2)
print("\nQ3:", Q3)
print("\nIQR:", IQR)

lower_bound = Q1 - (1.5 * IQR)
upper_bound = Q3 + (1.5 * IQR)

print("Lower Bound:", lower_bound)
print("Upper Bound:", upper_bound)

outliers = data[
    (data["bmi"] < lower_bound) |
    (data["bmi"] > upper_bound)
]

print("Total BMI outliers:", len(outliers))

columns = ["age", "HbA1c_level", "blood_glucose_level"]

for col in columns:
    Q1 = data[col].quantile(0.25)
    Q3 = data[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - (1.5 * IQR)
    upper_bound = Q3 + (1.5 * IQR)

    outliers = data[
        (data[col] < lower_bound) |
        (data[col] > upper_bound)
    ]

    print("\nColumn:", col)
    print("Lower Bound:", lower_bound)
    print("Upper Bound:", upper_bound)
    print("Outlier Count:", len(outliers))

