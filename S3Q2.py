import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
# Step 1: Load the dataset (assumes crash.csv is in the same directory)
df = pd.read_csv('crash.csv')
# Step 2: Check for null values and drop them
print("Null values:\n", df.isnull().sum())
df = df.dropna()
# Step 3: Select features and target
X = df[['Age', 'Speed']] # Independent variables
y = df['Survived'] # Dependent variable (0 or 1)
# Step 4: Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Step 5: Train Logistic Regression model
model = LogisticRegression()
model.fit(X_train, y_train)
# Step 6: Predict on test data
y_pred = model.predict(X_test)
# Step 7: Evaluate the model
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))