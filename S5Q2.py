from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
# Step 1: Load the Iris dataset
iris = load_iris()
X = iris.data # Features
y = iris.target # Labels
# Step 2: Split dataset into training and testing (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Step 3: Create KNN classifier with k=3 neighbors
knn = KNeighborsClassifier(n_neighbors=3)
# Step 4: Train the model
knn.fit(X_train, y_train)
# Step 5: Predict on test data
y_pred = knn.predict(X_test)
# Step 6: Evaluate the model
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=iris.target_names))