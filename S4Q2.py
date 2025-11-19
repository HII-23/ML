import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
# Sample dataset
data = {
'Area': [800, 1000, 1200, 1500, 1800, 2000, 2200],
'Price': [150000, 180000, 210000, 250000, 280000, 300000, 320000]
}
df = pd.DataFrame(data)
# Define features and target
X = df[['Area']] # Note: double brackets to get DataFrame
y = df['Price']
# Create and train model
model = LinearRegression()
model.fit(X, y)
# Predict prices
y_pred = model.predict(X)
# Plot results
plt.scatter(X, y, color='blue', label='Actual Price')
plt.plot(X, y_pred, color='red', label='Predicted Regression Line')
plt.xlabel('Area (sq ft)')
plt.ylabel('Price ($)')
plt.title('Simple Linear Regression - House Price Prediction')
plt.legend()
plt.grid(True)
plt.show()