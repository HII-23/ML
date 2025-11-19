import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
# Load the diabetes dataset (replace 'diabetes.csv' with your file path)
data = pd.read_csv('diabetes.csv')
# Display first few rows
print(data.head())
# Preprocessing: handle missing values if any (example: drop rows with missing data)
data = data.dropna()
# Optional: Drop non-numeric columns or columns you don't want to use (assuming all numeric here)
# Features for clustering (all columns except target if present)
# Assuming 'Outcome' column is the target, so we exclude it for clustering
if 'Outcome' in data.columns:
X = data.drop('Outcome', axis=1)
else:
X = data
# Scale features for better clustering performance
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Find the optimal number of clusters using the Elbow method
inertia = []
K_range = range(1, 11)
for k in K_range:
kmeans = KMeans(n_clusters=k, random_state=42)
kmeans.fit(X_scaled)
inertia.append(kmeans.inertia_)
# Plot the elbow curve
plt.figure(figsize=(8,5))
plt.plot(K_range, inertia, 'bx-')
plt.xlabel('Number of clusters')
plt.ylabel('Inertia')
plt.title('Elbow Method to Determine Optimal k')
plt.show()
# From the plot, select k (for example, k=3)
k = 3
kmeans = KMeans(n_clusters=k, random_state=42)
clusters = kmeans.fit_predict(X_scaled)
# Add cluster labels to original data
data['Cluster'] = clusters
# Show cluster counts
print(data['Cluster'].value_counts())
# Show cluster centers (scaled)
print("Cluster Centers (scaled features):")
print(kmeans.cluster_centers_)