import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
# Step 1: Sample house price dataset
data = {
'Area': [1500, 1800, 2400, 3000, 3500, 4000, 4200, 4600],
'Bedrooms': [3, 4, 3, 5, 4, 5, 4, 5],
'Age': [10, 5, 8, 3, 6, 2, 4, 1],
'Price': [300000, 360000, 400000, 500000, 480000, 550000, 580000, 620000]
}
df = pd.DataFrame(data)
# Step 2: Check for null values and remove (if any)
print("Null values:\n", df.isnull().sum())
df = df.dropna()
# Step 3: Define independent (X) and dependent (y) variables
X = df[['Area', 'Bedrooms', 'Age']]
y = df['Price']
# Step 4: Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Step 5: Train Multiple Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
# Step 6: Predict on test data
y_pred = model.predict(X_test)
# Step 7: Print results
print("\nPredicted Prices:", y_pred)
print("Actual Prices: ", list(y_test))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))
# Optional: Show model coefficients
print("\nModel Coefficients:")
print("Intercept:", model.intercept_)
print("Coefficients:", list(zip(X.columns, model.coef_)))