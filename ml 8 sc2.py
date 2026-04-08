print("24bad044 jayaraksha")
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

df = pd.read_csv(r"C:\Users\hp\Downloads\archive (6)\Groceries_dataset.csv")

print("Original Dataset:")
print(df.head())

basket = df.groupby(['Member_number', 'Date'])['itemDescription'].apply(list)

basket_df = pd.DataFrame(basket.tolist(), index=basket.index)

one_hot = pd.get_dummies(basket_df.stack()).groupby(level=0).sum()

basket = (one_hot > 0).astype(int)

print("\nOne Hot Encoded Dataset:")
print(basket.head())

x = basket.values

scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)

pca = PCA(n_components=2)
principal_components = pca.fit_transform(x_scaled)

pca_df = pd.DataFrame(principal_components, columns=['PC1', 'PC2'])

print("\nPCA Transformed Data:")
print(pca_df.head())

print("\nExplained Variance Ratio:")
print(pca.explained_variance_ratio_)

print("\nCumulative Variance:")
print(pca.explained_variance_ratio_.cumsum())

plt.figure(figsize=(8,5))
plt.bar(range(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_)
plt.xlabel("Principal Components")
plt.ylabel("Explained Variance Ratio")
plt.title("Scree Plot")
plt.show()

pca_full = PCA()
pca_full.fit(x_scaled)
cumulative_variance = pca_full.explained_variance_ratio_.cumsum()

plt.figure(figsize=(8,5))
plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o')
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Variance")
plt.title("Cumulative Variance Plot")
plt.grid(True)
plt.show()

plt.figure(figsize=(8,6))
plt.scatter(pca_df['PC1'], pca_df['PC2'], s=20)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA 2D Scatter Plot")
plt.show()
