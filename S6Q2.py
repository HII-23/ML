import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
# Step 1: Load the dataset
# Replace 'employee_data.csv' with your dataset path
data = pd.read_csv('employee_data.csv')
# Step 2: Preprocessing
# Check for missing values
print(data.isnull().sum())
# Drop rows with missing income values (assuming 'Income' column exists)
data = data.dropna(subset=['Income'])
# Extract the 'Income' column (reshape for scaler)
income_data = data[['Income']]
# Optional: Scale the data (important for K-means)
scaler = StandardScaler()
income_scaled = scaler.fit_transform(income_data)
# Step 3: Find optimal number of clusters using Elbow method
inertia = []
K = range(1, 10)
for k in K:
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(income_scaled)
inertia.append(kmeans.inertia_)
# Plot the elbow curve
plt.figure(figsize=(8, 5))
plt.plot(K, inertia, 'bx-')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method For Optimal k')
plt.show()
# Step 4: Apply K-means with chosen k (example: k=3)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
data['Income_Cluster'] = kmeans.fit_predict(income_scaled)
# Step 5: Analyze clusters
print(data.groupby('Income_Cluster')['Income'].describe())
# Visualize clusters
sns.boxplot(x='Income_Cluster', y='Income', data=data)
plt.title('Income Distribution by Cluster')
plt.show()