print("24bad044 jayaraksha")
import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
import networkx as nx

df = pd.read_csv(r"C:\Users\hp\Downloads\archive (6)\Groceries_dataset.csv")

print("Dataset Preview:")
print(df.head())

basket = df.groupby(['Member_number', 'Date'])['itemDescription'].apply(list)

basket_df = pd.DataFrame(basket.tolist(), index=basket.index)

one_hot = pd.get_dummies(basket_df.stack()).groupby(level=0).sum()

basket = (one_hot > 0)

print("\nOne Hot Encoded Dataset:")
print(basket.head())

frequent_itemsets = apriori(basket, min_support=0.02, use_colnames=True)

print("\nFrequent Itemsets:")
print(frequent_itemsets.head(20))

rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.3)

print("\nAssociation Rules:")
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(20))

strong_rules = rules[(rules['confidence'] >= 0.3) & (rules['lift'] > 1)]

print("\nStrong Rules:")
print(strong_rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']].head(20))

top_itemsets = frequent_itemsets.sort_values(by='support', ascending=False).head(10)

plt.figure(figsize=(10,5))
plt.bar(top_itemsets['itemsets'].astype(str), top_itemsets['support'])
plt.xticks(rotation=45)
plt.xlabel("Frequent Itemsets")
plt.ylabel("Support")
plt.title("Top Frequent Itemsets")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,5))
plt.scatter(rules['support'], rules['confidence'], s=100)
plt.xlabel("Support")
plt.ylabel("Confidence")
plt.title("Support vs Confidence")
plt.grid(True)
plt.show()

G = nx.DiGraph()

for _, row in strong_rules.head(10).iterrows():
    for ant in row['antecedents']:
        for cons in row['consequents']:
            G.add_edge(ant, cons, weight=row['lift'])

plt.figure(figsize=(10,7))
pos = nx.spring_layout(G, seed=42)
nx.draw(G, pos, with_labels=True, node_color='lightblue', node_size=2500, font_size=9, arrows=True)
plt.title("Association Rules Network Graph")
plt.show()
