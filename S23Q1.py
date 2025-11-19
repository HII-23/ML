import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import numpy as np
# Load the dataset
data = pd.read_csv('Salary_positions.csv')
# Features and target
X = data[['Level']] # Independent variable (2D)
y = data['Salary'] # Dependent variable
# Simple Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)
# Polynomial Regression (degree 3)
poly_features = PolynomialFeatures(degree=3)
X_poly = poly_features.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)
# Evaluate models using R^2 score
r2_lin = r2_score(y, y_pred_lin)
r2_poly = r2_score(y, y_pred_poly)
print(f"Simple Linear Regression R^2: {r2_lin:.4f}")
print(f"Polynomial Regression (degree 3) R^2: {r2_poly:.4f}")
# Predict salaries for level 11 and 12
levels_to_predict = np.array([[11], [12]])
# Linear prediction
pred_lin = lin_reg.predict(levels_to_predict)
# Polynomial prediction
levels_poly = poly_features.transform(levels_to_predict)
pred_poly = poly_reg.predict(levels_poly)
for i, level in enumerate(levels_to_predict):
print(f"Level {level[0]} predicted salary (Linear): ${pred_lin[i]:.2f}")
print(f"Level {level[0]} predicted salary (Polynomial): ${pred_poly[i]:.2f}")
# Which model fits better?
if r2_poly > r2_lin:
print("Polynomial Regression fits the data better.")
else:
print("Simple Linear Regression fits the data better.")