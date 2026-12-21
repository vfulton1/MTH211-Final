import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

names = ['Kailei Leo-Farol','Sara','Violet McAuliffe','annelise','Erin Barthe','Sahvanna Nunez','Leila Suess','Kylie','pascale','Levi Angert','Alexandra Zook','cb','Vivian Fulton','Etta Singer','Amelia Couvares','Amelia Sutphin Jones','Suner','Stella Guardado','Mary Rousakis','cali','Smilka Apodaca','ava','Viv','Maddy','Nora Ryan','Emma Moyle','Erin','Mo Armstrong','Elizabeth Nahstoll','Avery Jessen','Keira Quinn','Iris Wedemeyer','Elena','Lola Roganovic','Owen','liyana','Amelia','Greta Spitz','Kathryn Edmonds','Aranza Torres','Bisabella Beston-Bapulong','Bitna','alma warmoth','Rhea','Chloë Myers','zoe robinson','Aiden','Eleanor Kaplan','Hallie','faith kwon','Sarah Formica','Avery Johnson','Whitin / Sox','Charlotte Thackeray','Charlotte Bowe','eloise','Emily Bernstein','Sydney Fair','libby','Mari Ramos','Sam Rockrohr','Tatum','Lucy','Tanisha Chetty','Franny','Luka roganovic','Kait','Mari Fellenbaum','Ines Sison','Daniela Elias-da Silva','Liv','Rinny','Dahlia','Brendan','Justin','Wrenna Khalid-Bossie']


# Sample dataset (4 samples, 3 features)
X = np.array([
    [5, 5, 2, 3, 4, 3, 3, 4, 5, 3, 2, 4, 3, 1, 5, 5, 5, 4, 4, 5],
    [3, 5, 4, 4, 2, 5, 4, 3, 4, 5, 3, 5, 3, 1, 5, 5, 5, 4, 3, 5],
    [4, 5, 5, 2, 2, 4, 3, 2, 4, 4, 5, 4, 4, 1, 5, 5, 5, 4, 3, 4],
    [4, 3, 2, 3, 2, 3, 4, 2, 4, 1, 5, 4, 3, 4, 5, 5, 4, 4, 5, 3],
    [5, 5, 3, 3, 2, 5, 3, 2, 3, 4, 4, 5, 3, 3, 4, 5, 4, 5, 4, 4],
    [4, 3, 5, 4, 5, 4, 3, 1, 3, 3, 2, 3, 3, 4, 3, 4, 3, 2, 4, 1],
    [5, 5, 3, 5, 2, 3, 3, 1, 2, 2, 5, 2, 4, 4, 5, 4, 2, 5, 3, 5],
    [4, 4, 3, 3, 2, 5, 2, 4, 5, 3, 3, 3, 1, 4, 5, 4, 1, 5, 2, 4],
    [4, 5, 5, 1, 1, 4, 2, 5, 4, 3, 5, 4, 4, 1, 5, 5, 4, 3, 4, 4],
    [5, 4, 3, 2, 1, 5, 4, 3, 4, 5, 4, 5, 3, 4, 5, 5, 2, 3, 5, 4],
    [2, 2, 3, 4, 3, 2, 3, 2, 3, 3, 1, 1, 1, 3, 5, 5, 1, 2, 3, 4],
    [4, 1, 4, 3, 2, 4, 3, 1, 2, 4, 3, 5, 4, 5, 4, 5, 3, 3, 5, 4],
    [4, 4, 5, 3, 4, 5, 4, 2, 4, 5, 3, 5, 4, 1, 4, 5, 4, 3, 5, 5],
    [5, 5, 2, 5, 3, 4, 3, 2, 4, 2, 3, 1, 4, 2, 5, 5, 2, 3, 3, 4],
    [4, 4, 3, 4, 2, 4, 3, 3, 3, 5, 2, 4, 4, 1, 5, 4, 5, 5, 5, 5],
    [3, 4, 4, 1, 5, 3, 1, 1, 3, 5, 5, 3, 3, 4, 5, 5, 2, 5, 5, 4],
    [5, 4, 5, 4, 2, 4, 4, 2, 5, 4, 5, 4, 4, 2, 5, 4, 4, 2, 5, 4],
    [3, 3, 4, 2, 2, 5, 2, 2, 4, 3, 3, 4, 3, 2, 3, 4, 5, 3, 5, 5],
    [3, 5, 3, 2, 4, 4, 2, 1, 2, 4, 2, 4, 5, 4, 5, 5, 5, 5, 3, 4],
    [3, 3, 3, 2, 3, 4, 4, 2, 2, 3, 1, 3, 4, 4, 4, 2, 1, 4, 5, 4],
    [4, 4, 3, 1, 1, 1, 2, 1, 2, 2, 1, 5, 5, 4, 3, 2, 5, 3, 4, 3],
    [3, 4, 3, 4, 3, 3, 3, 2, 3, 4, 4, 4, 5, 3, 5, 5, 2, 4, 3, 5],
    [4, 5, 3, 2, 2, 3, 2, 5, 5, 2, 4, 4, 5, 1, 4, 5, 3, 5, 5, 5],
    [3, 3, 3, 4, 1, 4, 3, 4, 4, 3, 2, 4, 1, 1, 4, 5, 3, 5, 5, 3],
    [2, 3, 4, 4, 3, 4, 2, 2, 2, 2, 4, 3, 3, 4, 5, 4, 2, 3, 4, 5],
    [1, 4, 5, 5, 4, 3, 2, 5, 4, 3, 3, 5, 3, 2, 2, 5, 1, 4, 4, 3],
    [4, 5, 3, 4, 3, 4, 4, 2, 4, 4, 4, 4, 4, 1, 4, 5, 2, 4, 4, 4],
    [3, 3, 3, 4, 2, 1, 3, 3, 5, 2, 3, 4, 1, 3, 4, 4, 5, 2, 3, 3],
    [4, 4, 5, 3, 5, 1, 2, 1, 5, 3, 4, 1, 2, 1, 5, 4, 4, 4, 5, 3],
    [4, 1, 1, 4, 2, 5, 3, 1, 1, 5, 2, 4, 5, 3, 5, 2, 1, 5, 5, 4],
    [4, 3, 2, 4, 3, 4, 5, 2, 4, 3, 4, 4, 4, 4, 5, 5, 3, 5, 4, 5],
    [4, 3, 4, 3, 3, 3, 3, 3, 3, 2, 4, 3, 3, 2, 4, 5, 2, 3, 2, 4],
    [2, 4, 5, 3, 2, 5, 4, 1, 3, 3, 4, 4, 4, 4, 3, 2, 1, 5, 5, 5],
    [4, 5, 4, 2, 3, 3, 3, 3, 4, 1, 1, 1, 2, 3, 1, 5, 1, 3, 5, 2],
    [3, 4, 4, 5, 5, 4, 4, 5, 5, 3, 4, 5, 5, 3, 4, 4, 5, 3, 2, 5],
    [4, 4, 5, 4, 4, 3, 3, 3, 3, 4, 3, 1, 4, 1, 5, 2, 2, 4, 5, 5],
    [3, 5, 5, 4, 2, 5, 2, 2, 5, 5, 5, 2, 4, 5, 5, 5, 1, 3, 5, 2],
    [5, 5, 4, 2, 4, 1, 4, 1, 3, 5, 4, 5, 4, 1, 5, 5, 5, 5, 3, 3],
    [4, 3, 5, 3, 2, 5, 5, 4, 3, 2, 3, 4, 4, 1, 3, 5, 4, 5, 3, 4],
    [3, 4, 3, 4, 5, 4, 3, 4, 5, 4, 1, 4, 3, 3, 4, 5, 4, 3, 5, 4],
    [4, 4, 3, 5, 2, 5, 2, 2, 3, 4, 5, 4, 4, 1, 4, 5, 4, 5, 5, 5],
    [4, 5, 4, 3, 1, 4, 3, 2, 4, 3, 3, 2, 4, 1, 4, 4, 2, 1, 2, 3],
    [3, 4, 4, 3, 2, 2, 4, 5, 2, 1, 5, 5, 5, 2, 5, 2, 5, 2, 4, 5],
    [4, 3, 4, 1, 4, 1, 5, 4, 5, 4, 5, 4, 4, 4, 3, 5, 5, 5, 5, 5],
    [3, 3, 5, 4, 3, 2, 3, 3, 4, 5, 3, 4, 4, 1, 5, 5, 5, 3, 4, 5],
    [3, 5, 5, 4, 2, 5, 4, 1, 4, 1, 1, 4, 3, 2, 3, 5, 2, 4, 5, 5],
    [4, 4, 4, 3, 3, 4, 2, 5, 5, 4, 4, 4, 5, 2, 4, 5, 5, 4, 3, 5],
    [4, 4, 3, 3, 3, 4, 3, 2, 3, 4, 5, 4, 3, 4, 4, 5, 4, 5, 5, 5],
    [4, 5, 4, 2, 3, 5, 5, 3, 5, 5, 3, 4, 5, 4, 2, 5, 2, 1, 5, 5],
    [3, 5, 4, 4, 1, 5, 2, 2, 2, 3, 3, 2, 3, 4, 2, 5, 5, 5, 4, 3],
    [5, 5, 2, 3, 4, 1, 3, 4, 5, 1, 5, 5, 4, 4, 5, 5, 1, 3, 2, 4],
    [2, 3, 4, 2, 3, 1, 4, 4, 5, 2, 3, 1, 4, 1, 2, 5, 3, 3, 4, 5],
    [4, 4, 5, 1, 2, 2, 3, 3, 4, 5, 3, 4, 3, 4, 5, 5, 3, 5, 5, 5],
    [2, 4, 4, 4, 3, 3, 3, 4, 4, 3, 3, 4, 3, 1, 4, 5, 4, 5, 4, 1],
    [5, 4, 5, 5, 2, 5, 5, 3, 4, 2, 5, 5, 5, 4, 3, 5, 3, 5, 5, 5],
    [2, 4, 5, 2, 1, 1, 4, 3, 4, 5, 3, 4, 4, 4, 5, 5, 5, 4, 4, 5],
    [3, 3, 3, 4, 2, 4, 3, 2, 4, 3, 4, 4, 3, 5, 5, 4, 2, 3, 3, 4],
    [3, 4, 4, 2, 1, 1, 1, 2, 4, 3, 5, 4, 4, 1, 3, 3, 5, 3, 2, 4],
    [2, 5, 3, 5, 4, 1, 4, 5, 4, 2, 1, 2, 3, 1, 2, 5, 5, 2, 5, 3],
    [4, 4, 3, 5, 3, 5, 3, 1, 4, 4, 3, 4, 5, 4, 3, 4, 5, 4, 3, 5],
    [4, 4, 2, 4, 2, 1, 4, 2, 2, 3, 1, 5, 4, 3, 1, 5, 1, 5, 5, 3],
    [3, 4, 2, 5, 4, 3, 3, 3, 3, 3, 4, 4, 2, 4, 3, 5, 2, 5, 4, 5],
    [5, 5, 3, 3, 5, 3, 3, 5, 5, 4, 2, 4, 2, 1, 4, 4, 1, 5, 4, 2],
    [4, 5, 3, 4, 1, 1, 4, 1, 3, 3, 5, 4, 4, 1, 5, 4, 3, 3, 4, 5],
    [3, 3, 4, 1, 1, 3, 3, 3, 2, 5, 4, 4, 3, 2, 3, 4, 1, 3, 3, 4],
    [3, 3, 2, 2, 3, 4, 2, 4, 5, 5, 5, 1, 4, 5, 1, 5, 1, 3, 3, 5],
    [4, 4, 3, 3, 3, 5, 4, 3, 4, 5, 4, 5, 4, 2, 2, 5, 3, 5, 2, 4],
    [4, 5, 3, 4, 2, 2, 4, 1, 2, 4, 2, 4, 3, 1, 5, 5, 3, 5, 3, 5],
    [2, 4, 2, 4, 5, 5, 4, 3, 4, 4, 3, 4, 3, 3, 2, 5, 5, 5, 5, 5],
    [3, 4, 2, 3, 3, 1, 3, 4, 5, 4, 3, 4, 4, 3, 5, 5, 4, 5, 5, 5],
    [5, 4, 4, 2, 2, 4, 3, 3, 2, 1, 3, 4, 5, 5, 4, 5, 1, 5, 5, 5],
    [5, 5, 3, 5, 3, 2, 3, 3, 3, 4, 3, 4, 5, 1, 4, 5, 5, 4, 2, 3],
    [2, 5, 4, 4, 3, 3, 2, 1, 3, 2, 3, 4, 4, 3, 5, 5, 5, 5, 4, 5],
    [4, 5, 4, 3, 2, 5, 3, 4, 4, 5, 4, 4, 3, 2, 3, 5, 1, 5, 4, 5],
    [3, 4, 4, 3, 2, 5, 3, 3, 5, 3, 2, 5, 2, 3, 2, 2, 1, 4, 4, 3],
    [5, 3, 2, 4, 2, 3, 4, 2, 3, 5, 5, 4, 4, 2, 5, 4, 2, 2, 4, 5],
    ])



# this makes the PCA 2 dimensional so we can display it on a 2-axis graph
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)


# creating scatter plot of the results
plt.figure(figsize=(12, 10)) #controls dimensions, haven't figured out one that keeps it from crowding
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c="royalblue",
    edgecolors="k",
    s=80,
)

#adding names!! so we can see who's who
#should include an image of graph w and w/o names, can just comment this section out for w/o names
for i, (x_val, y_val) in enumerate(X_pca):
  plt.annotate(
      f"{names[i]}", (x_val, y_val), xytext=(6, 4), textcoords="offset points")
  

plt.title("Friendship PCA")
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()

for methods in ['ward', 'complete', 'average', 'single']:
    linked = linkage(X, method=methods)
    plt.figure(figsize=(10, 5))
    dendrogram(linked, labels=names, orientation='top', distance_sort='descending', show_leaf_counts=False)
    plt.title("Dendrogram")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.show()
