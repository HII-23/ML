import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
# Step 1: Load the dataset
df = pd.read_csv('mall_customers.csv')
# Step 2: Check and remove null values
print("Null values:\n", df.isnull().sum())
df = df.dropna()
# Step 3: Select features for clustering
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
# Step 4: Apply K-Means Clustering
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)
# Step 5: Visualize the clusters
plt.figure(figsize=(8, 6))
plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'],
c=df['Cluster'], cmap='rainbow', edgecolor='k', s=100)
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segments - KMeans Clustering')
plt.grid(True)
plt.show()