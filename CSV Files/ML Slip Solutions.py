










#S10Q1
# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load dataset
# Make sure Iris.csv contains columns like: Id, SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm, species
data = pd.read_csv("Iris.csv")

# Drop the Id column if present
if 'Id' in data.columns:
    data = data.drop('Id', axis=1)

# Separate features and target
X = data.drop('species', axis=1)   # Features
y = data['species']                # Target

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Apply PCA (reduce to 2 components for visualization)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Create a DataFrame with principal components
pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
pca_df['species'] = y

# Print explained variance ratio
print("Explained variance ratio:", pca.explained_variance_ratio_)

# Plot PCA result
plt.figure(figsize=(8,6))
for species in pca_df['species'].unique():
    subset = pca_df[pca_df['species'] == species]
    plt.scatter(subset['PC1'], subset['PC2'], label=species)

plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('PCA of Iris Dataset')
plt.legend()
plt.show()

#S10Q2
#Write a program to prepare Scatter Plot for Iris Dataset.
#Convert Categorical values into numeric format for a dataset

import pandas as pd
from pandas import ExcelFile
from pandas import ExcelWriter
from sklearn.preprocessing import LabelEncoder
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("Iris.csv")
PetalLengthCm = data["petal_length"]
PetalWidthCm = data["petal_width"]

x=[]
y=[]
x=list(PetalLengthCm)
y=list(PetalWidthCm)
plt.scatter(x,y,color="red")
plt.xlabel("PetalLengthCm")
plt.ylabel("PetalWidthCm")
plt.title('Data')
plt.show()

#categorial values in numerical format
le = LabelEncoder()
df = le.fit_transform(data['species'])
df2 = pd.DataFrame(df)
df3 = pd.concat((data,df2),axis=1)
print(df3)


#S12Q1
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("Iris.csv")
df = pd.DataFrame(data)

# Features and target
X = df[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
y = df['species']

# Split dataset into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create KNN Classifier with k=3 neighbors
knn = KNeighborsClassifier(n_neighbors=3)

# Train the model
knn.fit(X_train, y_train)

# Predict on test data
y_pred = knn.predict(X_test)

# Evaluate model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=y.unique()))

#S12Q2
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# Data input
data = pd.read_csv('Salary_positions.csv')
df = pd.DataFrame(data)
X = df[['Level']].values
y = df['Salary'].values

# Simple Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)
mse_lin = mean_squared_error(y, y_pred_lin)

# Polynomial Regression (degree 4)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)
mse_poly = mean_squared_error(y, y_pred_poly)

# Predictions for Level 11 and Level 12
new_levels = np.array([[11], [12]])
new_levels_poly = poly.transform(new_levels)
lin_pred = lin_reg.predict(new_levels)
poly_pred = poly_reg.predict(new_levels_poly)

print(f"Linear Regression MSE: {mse_lin:.2f}")
print(f"Polynomial Regression MSE: {mse_poly:.2f}")
print(f"Level 11 Salary (Linear): {lin_pred[0]:.2f}")
print(f"Level 12 Salary (Linear): {lin_pred[1]:.2f}")
print(f"Level 11 Salary (Polynomial): {poly_pred[0]:.2f}")
print(f"Level 12 Salary (Polynomial): {poly_pred[1]:.2f}")

# Optional: To see the coefficients for each model
print(f"Linear model coefficients: {lin_reg.coef_}, intercept: {lin_reg.intercept_}")
print(f"Polynomial model coefficients: {poly_reg.coef_}, intercept: {poly_reg.intercept_}")

#S18Q1
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Load dataset (only Glucose, BMI, Age)
data = pd.read_csv("diabetes_sample.csv")

X = data[["Glucose", "BMI", "Age"]]
y = data["Outcome"]

# Split into train & test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train KNN with fixed K=5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Accuracy
print("Accuracy:", knn.score(X_test, y_test))

# Predict for one new patient [Glucose, BMI, Age]
new_patient = [[85, 25, 21]]
prediction = knn.predict(scaler.transform(new_patient))[0]
print("New Patient Prediction:", "Diabetic (1)" if prediction == 1 else "Not Diabetic (0)")


#S18Q2
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# Data input
data = pd.read_csv('Salary_positions.csv')
df = pd.DataFrame(data)
X = df[['Level']].values
y = df['Salary'].values


# Polynomial Regression (degree 4)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)
mse_poly = mean_squared_error(y, y_pred_poly)

# Predictions for Level 11 and Level 12
new_levels = np.array([[11], [12]])
new_levels_poly = poly.transform(new_levels)
poly_pred = poly_reg.predict(new_levels_poly)

print(f"Polynomial Regression MSE: {mse_poly:.2f}")
print(f"Level 11 Salary (Polynomial): {poly_pred[0]:.2f}")
print(f"Level 12 Salary (Polynomial): {poly_pred[1]:.2f}")

#S19Q1
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# Data input
data = pd.read_csv('Salary_positions.csv')
df = pd.DataFrame(data)
X = df[['Level']].values
y = df['Salary'].values

# Simple Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)
mse_lin = mean_squared_error(y, y_pred_lin)

# Polynomial Regression (degree 4)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)
mse_poly = mean_squared_error(y, y_pred_poly)

# Predictions for Level 11 and Level 12
new_levels = np.array([[11], [12]])
new_levels_poly = poly.transform(new_levels)
lin_pred = lin_reg.predict(new_levels)
poly_pred = poly_reg.predict(new_levels_poly)

print(f"Linear Regression MSE: {mse_lin:.2f}")
print(f"Polynomial Regression MSE: {mse_poly:.2f}")
print(f"Level 11 Salary (Linear): {lin_pred[0]:.2f}")
print(f"Level 12 Salary (Linear): {lin_pred[1]:.2f}")
print(f"Level 11 Salary (Polynomial): {poly_pred[0]:.2f}")
print(f"Level 12 Salary (Polynomial): {poly_pred[1]:.2f}")

#S19Q2
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import pandas as pd

# Sample weather dataset (replace with your CSV if needed)
data = pd.read_csv('weather.csv')
df = pd.DataFrame(data)

# Encode categorical variables to numbers (except 'Windy' which is boolean)
label_encoders = {}
for column in df.columns:
    if df[column].dtype == object:
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column])
        label_encoders[column] = le

# Features and target
X = df.drop('Play', axis=1)
y = df['Play']

# Split into train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Initialize Naive Bayes classifier
model = GaussianNB()

# Train the model
model.fit(X_train, y_train)

# Predict on test set
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f'Accuracy: {accuracy:.2f}')

# Example input for prediction
input_data = {
    'Outlook': ['Sunny'],
    'Temperature': ['Cool'],
    'Humidity': ['High'],
    'Windy': [False]
}
input_df = pd.DataFrame(input_data)

# Encode the input with the same label_encoders (again, skip boolean column)
for column in input_df.columns:
    if column in label_encoders:
        input_df[column] = label_encoders[column].transform(input_df[column])

# Predict play outcome
input_pred = model.predict(input_df)
# Decode prediction back to original label
play_pred = label_encoders['Play'].inverse_transform(input_pred)
print('Prediction for input:', play_pred[0])  # Outputs 'Yes' or 'No'


#S22Q1
#Write a program to implement
#simple Linear Regression for predicting house price

#First find all null values in the dataset and remove them
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


#Load Data
data={
    'Area':[1000,1500,2000,2500,3000,None,3500],
    'Price':[10000,15000,20000,25000,30000,32000,None]
    }

df = pd.DataFrame(data)

#Find and remove null values
print("Null values in the Dataset\n",df.isnull().sum())

df_cleaned=df.dropna()

#Define features(X) and target(y)
X=df_cleaned[['Area']] #Independent
y=df_cleaned[['Price']] #Dependent


#Predict
model = LinearRegression()
model.fit(X,y)
y_pred = model.predict(X)


#Plot result
plt.scatter(X,y,color='blue',label="Actual")
plt.plot(X,y_pred,color='red',label="Predicted Line")
plt.xlabel("Area(sq ft)")
plt.ylabel("Price")
plt.title("Simple Linear Regression - House Price Presucition")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


#S22Q2
#Use Apriori algorithm on groceries dataset to find which items are brought together
#Use min-support = 0.25

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori
import pandas as pd
# Sample groceries dataset (each sub-list is a transaction)
dataset = [
['milk', 'bread', 'eggs'],
['bread', 'butter'],
['milk', 'bread', 'butter', 'eggs'],
['bread'],
['milk', 'bread', 'butter'],
['milk', 'eggs'],
['bread', 'eggs'],
['milk', 'bread', 'butter']
]
# Step 1: One-hot encode the dataset
te = TransactionEncoder()
te_array = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_array, columns=te.columns_)
# Step 2: Apply Apriori algorithm with min_support=0.25
frequent_itemsets = apriori(df, min_support=0.25, use_colnames=True)
# Step 3: Show frequent itemsets
print("Frequent Itemsets (min_support = 0.25):")
print(frequent_itemsets)

#S23Q1
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# Data input
data = pd.read_csv('Salary_positions.csv')
df = pd.DataFrame(data)
X = df[['Level']].values
y = df['Salary'].values

# Simple Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)
mse_lin = mean_squared_error(y, y_pred_lin)

# Polynomial Regression (degree 4)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)
mse_poly = mean_squared_error(y, y_pred_poly)

# Predictions for Level 11 and Level 12
new_levels = np.array([[11], [12]])
new_levels_poly = poly.transform(new_levels)
lin_pred = lin_reg.predict(new_levels)
poly_pred = poly_reg.predict(new_levels_poly)

print(f"Linear Regression MSE: {mse_lin:.2f}")
print(f"Polynomial Regression MSE: {mse_poly:.2f}")
print(f"Level 11 Salary (Linear): {lin_pred[0]:.2f}")
print(f"Level 12 Salary (Linear): {lin_pred[1]:.2f}")
print(f"Level 11 Salary (Polynomial): {poly_pred[0]:.2f}")
print(f"Level 12 Salary (Polynomial): {poly_pred[1]:.2f}")

#S23Q2
import pandas as pd

data=pd.read_csv('data.csv')

df = pd.DataFrame(data)

print("Data with null values \n",df)
print("\n")
print("Null Values in Dataset \n",df.isnull().sum())

print("\nData after removing null entries \n",df.dropna())


#S26Q1
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Load dataset (only Glucose, BMI, Age)
data = pd.read_csv("diabetes_sample.csv")

X = data[["Glucose", "BMI", "Age"]]
y = data["Outcome"]

# Split into train & test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train KNN with fixed K=5
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

# Accuracy
print("Accuracy:", knn.score(X_test, y_test))

# Predict for one new patient [Glucose, BMI, Age]
new_patient = [[85, 25, 21]]
prediction = knn.predict(scaler.transform(new_patient))[0]
print("New Patient Prediction:", "Diabetic (1)" if prediction == 1 else "Not Diabetic (0)")


#S26Q2
#Use Apriori algorithm on groceries dataset to find which items are brought together
#Use min-support = 0.25

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori
import pandas as pd
# Sample groceries dataset (each sub-list is a transaction)
dataset = [
['milk', 'bread', 'eggs'],
['bread', 'butter'],
['milk', 'bread', 'butter', 'eggs'],
['bread'],
['milk', 'bread', 'butter'],
['milk', 'eggs'],
['bread', 'eggs'],
['milk', 'bread', 'butter']
]
# Step 1: One-hot encode the dataset
te = TransactionEncoder()
te_array = te.fit(dataset).transform(dataset)
df = pd.DataFrame(te_array, columns=te.columns_)
# Step 2: Apply Apriori algorithm with min_support=0.25
frequent_itemsets = apriori(df, min_support=0.25, use_colnames=True)
# Step 3: Show frequent itemsets
print("Frequent Itemsets (min_support = 0.25):")
print(frequent_itemsets)


#S27Q1
# Import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Sample dataset (you can replace with your CSV file)
data = {
    'Area': [1200, 1400, 1600, 1800, 2000, 2200, 2500, 2700, 3000, 3200],
    'Bedrooms': [2, 3, 3, 4, 4, 4, 5, 5, 5, 6],
    'Age': [10, 15, 20, 8, 12, 6, 5, 7, 3, 4],
    'Price': [200000, 250000, 270000, 300000, 320000, 350000, 400000, 420000, 450000, 480000]
}

# Convert to DataFrame
df = pd.DataFrame(data)

# Features (independent variables) and target (dependent variable)
X = df[['Area', 'Bedrooms', 'Age']]
y = df['Price']

# Split into train (80%) and test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create Linear Regression model
model = LinearRegression()

# Train the model
model.fit(X_train, y_train)

# Predict on test data
y_pred = model.predict(X_test)

# Evaluate the model
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# Show predictions
results = pd.DataFrame({'Actual Price': y_test, 'Predicted Price': y_pred})
print(results)


# New house with correct feature names
area = int(input("Enter house area:- "))
beds = int(input("Enter no of bedrooms:- "))
age = int(input("Age :- "))
new_house = pd.DataFrame([[area, beds, age]], columns=['Area', 'Bedrooms', 'Age'])

predicted_price = model.predict(new_house)
print("Predicted price for new house:", predicted_price[0])


#S27Q2
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error

# Data input
data = pd.read_csv('Salary_positions.csv')
df = pd.DataFrame(data)
X = df[['Level']].values
y = df['Salary'].values

# Simple Linear Regression
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_pred_lin = lin_reg.predict(X)
mse_lin = mean_squared_error(y, y_pred_lin)

# Polynomial Regression (degree 4)
poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression()
poly_reg.fit(X_poly, y)
y_pred_poly = poly_reg.predict(X_poly)
mse_poly = mean_squared_error(y, y_pred_poly)

# Predictions for Level 11 and Level 12
new_levels = np.array([[11], [12]])
new_levels_poly = poly.transform(new_levels)
lin_pred = lin_reg.predict(new_levels)
poly_pred = poly_reg.predict(new_levels_poly)

print(f"Linear Regression MSE: {mse_lin:.2f}")
print(f"Polynomial Regression MSE: {mse_poly:.2f}")
print(f"Level 11 Salary (Linear): {lin_pred[0]:.2f}")
print(f"Level 12 Salary (Linear): {lin_pred[1]:.2f}")
print(f"Level 11 Salary (Polynomial): {poly_pred[0]:.2f}")
print(f"Level 12 Salary (Polynomial): {poly_pred[1]:.2f}")

# Optional: To see the coefficients for each model
print(f"Linear model coefficients: {lin_reg.coef_}, intercept: {lin_reg.intercept_}")
print(f"Polynomial model coefficients: {poly_reg.coef_}, intercept: {poly_reg.intercept_}")
