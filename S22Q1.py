import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

df = pd.read_csv("house.csv")

print("Null Values in datasets:\n",df.isnull().sum())

df_clean = df.dropna()

print("\nDataset after removing nulls:\n",df_clean.info())

x = df_clean[['SquareFeet','Bedrooms','Age']]
y = df_clean['Price']

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("\nModel Coefficient:")
for feature,coef in zip(x.columns,model.coef_):
  # print(feature,coef
  print(f"{feature}:{coef:.2f}")
print("Model Intercept:",model.intercept_)
print("Mean Squared Error:",mean_squared_error(y_test, y_pred))
print("R-squared Score:",r2_score(y_test, y_pred))

plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test,y=y_pred)
# sns.lineplot(x=x_test['SquareFeet'], y=y_pred, label='Predicted Prices', color='red')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('House Price Prediction')
plt.plot([y.min(),y.max()],[y.min(),y.max()],'--r')
plt.show()