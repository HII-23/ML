import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
# Step 1: Load the dataset
# Make sure Salary_positions.csv has columns: Level, Salary
data = pd.read_csv('Salary_positions.csv')
# Step 2: Define input and output
X = data[['Level']] # Independent variable (2D array)
y = data['Salary'] # Dependent variable
# Step 3: Create Polynomial features (degree 4 for example)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
# Step 4: Fit Polynomial Linear Regression
model = LinearRegression()
model.fit(X_poly, y)
# Step 5: Predict using the model
y_pred = model.predict(X_poly)
# Step 6: Visualize the polynomial regression curve
plt.scatter(X, y, color='red', label='Actual Salary')
plt.plot(X, y_pred, color='blue', label='Polynomial Regression (Degree 4)')
plt.title('Polynomial Regression on Salary vs Level')
plt.xlabel('Position Level')
plt.ylabel('Salary')
plt.legend()
plt.grid(True)
plt.show()
# Step 7: Predict salaries for level 11 and 12
levels_to_predict = np.array([[11], [12]])
levels_poly = poly.transform(levels_to_predict)
predicted_salaries = model.predict(levels_poly)
# Output the predictions
for level, salary in zip([11, 12], predicted_salaries):
print(f"Predicted salary for level {level}: ${salary:.2f}")