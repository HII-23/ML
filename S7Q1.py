import pandas as pd
from sklearn.linear_model import LinearRegression
# Load dataset
data = pd.read_csv('Salary_positions.csv')
# Extract features (Level) and target (Salary)
X = data[['Level']] # Feature needs to be 2D for sklearn
y = data['Salary']
# Create and fit the model
model = LinearRegression()
model.fit(X, y)
# Predict salaries for level 11 and 12
levels_to_predict = [[11], [12]]
predicted_salaries = model.predict(levels_to_predict)
# Print the predictions
for level, salary in zip([11, 12], predicted_salaries):
print(f"Predicted salary for level {level}: ${salary:.2f}")