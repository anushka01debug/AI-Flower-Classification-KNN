from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import pandas as pd
# =========================================
# LOAD IRIS DATASET
# =========================================

iris = load_iris()

# Convert dataset into dataframe
df = pd.DataFrame(iris.data, columns=iris.feature_names)

# Add target column
df['target'] = iris.target

print("=" * 60)
print("IRIS FLOWER DATASET")
print("=" * 60)

print("\nFirst 5 Rows of Dataset:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nFlower Categories:")
print(iris.target_names)

# =========================================
# FEATURES AND LABELS
# =========================================

X = df.drop('target', axis=1)
y = df['target']

# =========================================
# TRAIN-TEST SPLIT
# =========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\n" + "=" * 60)
print("TRAIN TEST SPLIT")
print("=" * 60)

print(f"\nTraining Data Shape : {X_train.shape}")
print(f"Testing Data Shape  : {X_test.shape}")

# =========================================
# FEATURE SCALING
# =========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature Scaling Applied Successfully!")

# =========================================
# CREATE KNN MODEL
# =========================================

model = KNeighborsClassifier(n_neighbors=3)

# Train model
model.fit(X_train, y_train)

print("\nKNN Model Trained Successfully!")

# =========================================
# MAKE PREDICTIONS
# =========================================

predictions = model.predict(X_test)

# =========================================
# MODEL EVALUATION
# =========================================

accuracy = accuracy_score(y_test, predictions)

cm = confusion_matrix(y_test, predictions)

f1 = f1_score(y_test, predictions, average='weighted')

# =========================================
# HUMAN-READABLE OUTPUT
# =========================================

flower_names = iris.target_names

print("\n" + "=" * 60)
print("FLOWER PREDICTION RESULTS")
print("=" * 60)

for i in range(len(predictions)):

    predicted_flower = flower_names[predictions[i]]
    actual_flower = flower_names[y_test.iloc[i]]

    print(f"\nFlower {i+1}")

    print(f"Predicted Flower : {predicted_flower}")

    print(f"Actual Flower    : {actual_flower}")

    if predictions[i] == y_test.iloc[i]:
        print("Result            : Correct Prediction ✅")
    else:
        print("Result            : Wrong Prediction ❌")

# =========================================
# PERFORMANCE SUMMARY
# =========================================

print("\n" + "=" * 60)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 60)

print(f"\nAccuracy Score : {accuracy * 100:.2f}%")

print("Meaning        : Percentage of correct predictions")

print(f"\nF1 Score       : {f1:.2f}")

print("Meaning        : Overall balanced performance of the AI model")

print("\nConfusion Matrix:\n")

print(cm)

print("""
Confusion Matrix Meaning:
- Diagonal values = Correct predictions
- Other values    = Wrong predictions

Higher diagonal values mean better model performance.
""")

print("=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)
# ============================================================
# USER INPUT PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("PREDICT YOUR OWN FLOWER")
print("=" * 60)

# Take user input
sepal_length = float(input("Enter Sepal Length (cm): "))

sepal_width = float(input("Enter Sepal Width (cm): "))

petal_length = float(input("Enter Petal Length (cm): "))

petal_width = float(input("Enter Petal Width (cm): "))

# Create input data
user_data = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

# Apply scaling
user_data = scaler.transform(user_data)

# Predict flower
prediction = model.predict(user_data)

# Convert prediction into flower name
flower_name = flower_names[prediction[0]]

print("\nPredicted Flower Type:", flower_name)