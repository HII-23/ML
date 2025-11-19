import pandas as pd
# Step 1: Load the dataset
# You can replace the file path with your own dataset file path
data = pd.read_csv('your_dataset.csv')
# Step 2: Check for null values
print("Null values in each column before removal:")
print(data.isnull().sum()) # This will show the count of null values in each column
# Step 3: Remove rows with any null values
data_cleaned = data.dropna()
# Step 4: Check again for null values
print("\nNull values in each column after removal:")
print(data_cleaned.isnull().sum()) # This will show if any null values remain
# Step 5: Save the cleaned dataset to a new CSV file
data_cleaned.to_csv('cleaned_dataset.csv', index=False)
# Optionally: Display first few rows of cleaned dataset to verify
print("\nFirst few rows of cleaned dataset:")
print(data_cleaned.head())