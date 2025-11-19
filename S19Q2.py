import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report
# Step 1: Load the Weather Forecast Dataset
# Assuming the dataset is in CSV format with features like 'Temperature', 'Humidity',
'Wind', and target 'Rain'
df = pd.read_csv('weather_forecast.csv') # Replace with your dataset path
# Step 2: Preprocess the Data
# Check for missing values
print(df.isnull().sum())
# Encode categorical variables (if any)
# For example, if 'Rain' is a categorical variable (Yes/No), we can encode it as 1 (Yes)
and 0 (No)
df['Rain'] = df['Rain'].map({'Yes': 1, 'No': 0})
# Separate features and target
X = df.drop('Rain', axis=1) # Features (Temperature, Humidity, Wind, etc.)
y = df['Rain'] # Target variable
# Step 3: Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3,
random_state=42)
# Step 4: Train the Naive Bayes model
nb_model = GaussianNB()
nb_model.fit(X_train, y_train)
# Step 5: Make predictions
y_pred = nb_model.predict(X_test)
# Step 6: Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy * 100:.2f}%")
# Print classification report
print("Classification Report:")
print(classification_report(y_test, y_pred))