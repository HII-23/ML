# Sample dataset as dictionary
data = {
'Area': [1000, 1500, 2000, 2500, 3000, None, 3500],
'Price': [100000, 150000, 200000, 250000, 300000, 320000, None]
}
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# Step 1: Load sample dataset
data = {
'Area': [1000, 1500, 2000, 2500, 3000, None, 3500],
'Price': [100000, 150000, 200000, 250000, 300000, 320000, None]
}
df = pd.DataFrame(data)
# Step 2: Find and remove null values
print("Null values in dataset:\n", df.isnull().sum())
df_cleaned = df.dropna()
# Step 3: Define features (X) and target (y)
X = df_cleaned[['Area']] # Independent variable
y = df_cleaned['Price'] # Dependent variable
# Step 4: Fit Simple Linear Regression model
model = LinearRegression()
model.fit(X, y)
# Step 5: Predict
y_pred = model.predict(X)
# Step 6: Plot results
plt.scatter(X, y, color='blue', label='Actual')
plt.plot(X, y_pred, color='red', label='Predicted Line')
plt.xlabel('Area (sq ft)')
plt.ylabel('Price')
plt.title('Simple Linear Regression - House Price Prediction')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()