import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import load_iris
# Step 1: Load dataset
# You can replace this with a CSV file if you have one
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv'
df = pd.read_csv(url)
# Step 2: Check and remove null values
print("Null values:\n", df.isnull().sum())
df_clean = df.dropna()
# Step 3: Select features for clustering (excluding Channel and Region for now)
features = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']
X = df_clean[features]
# Optional: Standardize the data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Step 4: Apply Agglomerative Clustering (let's choose 3 clusters)
agglo = AgglomerativeClustering(n_clusters=3)
labels = agglo.fit_predict(X_scaled)
# Step 5: Add labels to the DataFrame
df_clean['Cluster'] = labels
# Step 6: (Optional) Reduce dimensions to 2D using PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
# Step 7: Plot the clusters
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap='viridis', edgecolor='k')
plt.title('Agglomerative Clustering of Wholesale Customers')
plt.xlabel('PCA Component 1')
plt.ylabel('PCA Component 2')
plt.grid(True)
plt.show()