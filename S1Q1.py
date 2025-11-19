from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori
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