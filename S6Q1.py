import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_boston
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
# Load Boston Housing dataset
boston = load_boston()
X = boston.data[:, 5].reshape(-1, 1) # Use RM (average number of rooms) as feature
y = boston.target
# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Transform features to polynomial features degree 2
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
# Fit Linear Regression model on polynomial features
model = LinearRegression()
model.fit(X_train_poly, y_train)
# Predict
y_pred = model.predict(X_test_poly)
# Evaluate
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.2f}")
print(f"R² Score: {r2_score(y_test, y_pred):.2f}")
# Plot results
plt.scatter(X_test, y_test, color='blue', label='Actual Prices')
X_test_sorted = np.sort(X_test, axis=0)
plt.plot(X_test_sorted, model.predict(poly.transform(X_test_sorted)), color='red', label='Polynomial Regression')
plt.xlabel('Average Number of Rooms (RM)')
plt.ylabel('House Price ($1000s)')
plt.title('Polynomial Regression on Boston Housing Dataset')
plt.legend()
plt.show()