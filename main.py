# Import libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Display first 5 rows
print(df.head())

# Select required columns
X = df[['Annual Income', 'Spending Score']]

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("visuals/elbow_method.png")

plt.show()

# Train KMeans Model
kmeans = KMeans(n_clusters=5, random_state=42)

clusters = kmeans.fit_predict(X_scaled)

# Add cluster column
df['Cluster'] = clusters

# Visualize Customer Segments
plt.figure(figsize=(10,6))

sns.scatterplot(
    x=df['Annual Income'],
    y=df['Spending Score'],
    hue=df['Cluster'],
    palette='Set2',
    s=100
)

plt.title("Customer Segments")

plt.savefig("visuals/customer_segments.png")

plt.show()

# Print cluster counts
print(df['Cluster'].value_counts())