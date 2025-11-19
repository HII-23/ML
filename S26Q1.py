import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
# Step 1: Load the dataset (use your local dataset or the following URL for Indian
Diabetes dataset)
url = 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indiansdiabetes.
data.csv'
columns = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin',
'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome']
# Load dataset into a pandas dataframe
data = pd.read_csv(url, header=None, names=columns)
# Step 2: Preprocess the data
# Handle missing values (replace zeros with NaN where appropriate, then fill them)
data.replace(0, np.nan, inplace=True)
data.fillna(data.mean(), inplace=True)
# Step 3: Split the data into features (X) and target (y)
X = data.drop('Outcome', axis=1)
y = data['Outcome']
# Step 4: Standardize the features (important for KNN)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Step 5: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2,
random_state=42)
# Step 6: Train KNN model and evaluate the performance for different values of K
# Function to find the optimal K
def optimal_k(X_train, X_test, y_train, y_test):
accuracies = []
for k in range(1, 21): # Test for K values from 1 to 20
knn = KNeighborsClassifier(n_neighbors=k)
knn.fit(X_train, y_train)
accuracy = knn.score(X_test, y_test)
accuracies.append(accuracy)
# Plotting K vs accuracy
plt.plot(range(1, 21), accuracies, marker='o')
plt.xlabel('Value of K')
plt.ylabel('Accuracy')
plt.title('Accuracy vs K')
plt.show()

optimal_k_value, max_accuracy = optimal_k(X_train, X_test, y_train, y_test)
print(f"Optimal value of K: {optimal_k_value} with accuracy: {max_accuracy}")
# Step 7: Train the KNN model with the optimal K and evaluate it
knn_optimal = KNeighborsClassifier(n_neighbors=optimal_k_value)
knn_optimal.fit(X_train, y_train)
# Evaluate on the test data
y_pred = knn_optimal.predict(X_test)
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))