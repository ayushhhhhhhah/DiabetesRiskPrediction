import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE

# 1. Load dataset
data = pd.read_csv("../dataset/diabetes_prediction_dataset.csv")

#check and verify the data structure of the loaded data
print("Original dataset:", data.shape)

# 2. Remove duplicate records
data = data.drop_duplicates()
print("Cleaned dataset:", data.shape)

# 3. Separate features (X) and target (y) for train and test model
X = data.drop("diabetes", axis=1)
y = data["diabetes"]
#verify the shape of the separated data
print("Features shape:", X.shape)
print("Target shape:", y.shape)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
#Checking train and test data shape
print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

# 5. Define column groups
categorical_columns = ["gender", "smoking_history"]

numerical_columns = [
    "age",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level"
]

binary_columns = ["hypertension", "heart_disease"]


# 6. Define categorical transformer
categorical_transformer = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=False
)


# 7. Create preprocessing transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", categorical_transformer, categorical_columns),
        ("numerical", StandardScaler(), numerical_columns),
        ("binary", "passthrough", binary_columns)
    ]
)


# 8. Apply preprocessing
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


# 9. Check processed data
print("\nProcessed training data:", X_train_processed.shape)
print("Processed testing data:", X_test_processed.shape)

print("\nPreprocessing completed successfully!")

print("\nFirst 5 processed training records:")
print(X_train_processed[:5])

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

# 11. Train the model
model.fit(X_train_processed, y_train)
print("\nModel training completed!")

# 12. Make predictions
y_pred = model.predict(X_test_processed)

print("\nFirst 10 predictions:")
print(y_pred[:10])

print("\nFirst 10 actual values:")
print(y_test.iloc[:10].values)

# 13. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy * 100, "%")

# 14. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print("\nConfusion Matrix:")
print(cm)

# 15. Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 16. Apply SMOTE
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train_processed,
    y_train
)

print("\nBefore SMOTE:")
print(y_train.value_counts())

print("\nAfter SMOTE:")
print(y_train_smote.value_counts())

# 17. Train Logistic Regression with SMOTE data
smote_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

smote_model.fit(X_train_smote, y_train_smote)

print("\nSMOTE model training completed!")

# 18. Make predictions using SMOTE model
y_pred_smote = smote_model.predict(X_test_processed)

print("\nFirst 10 SMOTE predictions:")
print(y_pred_smote[:10])

# 19. SMOTE Model Evaluation

smote_accuracy = accuracy_score(y_test, y_pred_smote)

print("\nSMOTE Model Accuracy:", smote_accuracy * 100, "%")

print("\nSMOTE Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_smote))

print("\nSMOTE Classification Report:")
print(classification_report(y_test, y_pred_smote))