#!/usr/bin/env python
# coding: utf-8

# In[245]:


#First, I will import the required packages
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

#Importing data from sheets
sheet_id = "1d_Zl1Ly_UWrwjDhIZyo_w4wOtstNRvAh3UBhe8hi3YI"
gid = "298203855"
csv_url = f"https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=csv&gid={gid}"
responses = pd.read_csv(csv_url) #responses is just the stuff in the sheet

#Isolating only the numbers using .iloc[] (integer based indexing)
#This is the non-standardized data set
responses1 = responses.iloc[0:76,3:23]

#Creating standardized data set
sc = StandardScaler()
responses2 = sc.fit_transform(responses1)

#VARIABLES CHECKPOINT: responses1 is not standardized, responses2 is standardized, and both are just the numbers 


# In[269]:


#CREATING COVARIANCE MATRICES
#The first step is to center the data by subtracting the mean of each column from itself
res1_c = responses1 - np.mean(responses1, axis = 0)
res2_c = responses2 - np.mean(responses2, axis = 0)

#The next step is computing the unscaled covariance matrix by multiplying the transpose of the matrix by the matrix

#using numpy package to transpose matrices
res1_cT = res1_c.T 
res2_cT = res2_c.T

#multiplying them together to create covariance matrices
C1 = res1_cT @ res1_c
C2 = res2_cT @ res2_c

from numpy.linalg import eig

#Next, we find the eigenvectors of the covariance matrices and sort them by largest eigenvalue

#finding eigenvalues and eigenvectors
val1, vec1 = np.linalg.eigh(C1)
val2, vec2 = np.linalg.eigh(C2)

#sorting eigenvectors by largest eigenvalues
idx1 = val1.argsort()[::-1]
valsort1 = val1[idx1]
vecsort1 = vec1[:,idx1]

#selecting the eigenvectors with the two greatest eigenvalues, these are our principal directions
top2_1 = vecsort1[:,:2]
top2_2 = vecsort2[:,:2]

#Next, we project the centered data onto the principal directions by multiplying the centered matrices by the eigen vectors with the largest eigenvalues

#This gives us matrices where the columns are the principal component vectors. Each row of scores gives one person's coordinates in the new basis.

scores1 = res1_c @ top2_1
scores2 = res2_c @ top2_2


# In[265]:


#PLOTTING NON STANDARDIZED DATA
plt.figure(figsize=(15, 8))
plt.figure(figsize=(20, 10)) #first controls width, second controls height
plt.scatter(
    scores1.iloc[:, 0],
    scores1.iloc[:, 1],
    c="royalblue",
    edgecolors="k",
    s=80,
)
#Extracting the names from the google sheet. We only do this here as we can now use the variable for other graphs. 
names = responses['What is your name?'].values

#Adding names to the plot
for i, (x_val, y_val) in enumerate(scores1.iloc):
  plt.annotate(
      f"{names[i]}", (x_val, y_val), xytext=(6, 4), textcoords="offset points"
  )
#Finalizing plot
plt.title("Friendship PCA Non-Standardized")
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()    


# In[248]:


#PLOTTING STANDARDIZED DATA
plt.figure(figsize=(15, 8))
plt.figure(figsize=(20, 10)) #first controls width, second controls height
plt.scatter(
    scores2[:, 0],
    scores2[:, 1],
    c="royalblue",
    edgecolors="k",
    s=80,
)
#Adding names to the plot
#for i, (x_val, y_val) in enumerate(scores2):
  #plt.annotate(
      #f"{names[i]}", (x_val, y_val), xytext=(6, 4), textcoords="offset points"
  #)

#Finalizing plot
plt.title("Friendship PCA Standardized")
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show() 
plt.show()


# In[275]:


from sklearn.decomposition import PCA

#Running data through the function
pca = PCA(n_components=2)
pca1 = pca.fit_transform(responses1)
pca2 = pca.fit_transform(responses2)

#PLOTTING NON-STANDARDIZED DATA
plt.figure(figsize=(20, 10)) #first controls width, second controls height
plt.scatter(
    pca1[:, 0],
    pca1[:, 1],
    c="royalblue",
    edgecolors="k",
    s=80,
)
#adding names
#for i, (x_val, y_val) in enumerate(pca1):
  #plt.annotate(
      #f"{names[i]}", (x_val, y_val), xytext=(6, 4), textcoords="offset points"
  #)
#finalizing plot
plt.title("Friendship PCA Non-Standardized")
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()
plt.show()


# In[280]:


#PLOTTING STANDARDIZED DATA
plt.figure(figsize=(20, 10)) #first controls width, second controls height
plt.scatter(
    pca2[:, 0],
    pca2[:, 1],
    c="royalblue",
    edgecolors="k",
    s=80,
)

for i, (x_val, y_val) in enumerate(pca2):
  plt.annotate(
      f"{names[i]}", (x_val, y_val), xytext=(6, 4), textcoords="offset points"
  )

plt.title("Friendship PCA Standardized")
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.grid(True, linestyle=":", alpha=0.6)
plt.tight_layout()
plt.show()
plt.show()


# In[288]:


#CLUSTERING USING K-MEANS
#ELBOW METHOD USING DISTORTION METRIC
from sklearn.cluster import KMeans
from sklearn import metrics
from scipy.spatial.distance import cdist
#initializing list and dictionary
distortions = []
mapping1 = {}

#selecting range of k-values
K = range(1, 10)

#Runing k-means and calculating WCSS
for k in K:
    kmeanModel = KMeans(n_clusters=k, random_state=42).fit(pca1)
    distortions.append(sum(np.min(cdist(pca1, kmeanModel.cluster_centers_, 'euclidean'), axis=1)**2) / pca1.shape[0])
    inertias.append(kmeanModel.inertia_)
    mapping1[k] = distortions[-1]

#Display and plot results
print("Distortion values:")
for key, val in mapping1.items():
    print(f'{key} : {val}')

plt.plot(K, distortions, 'bx-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Distortion')
plt.title('The Elbow Method using Distortion')
plt.show()


# In[372]:


#K-MEANS CLUSTERING

#INTIALIZE RANDOM CENTROIDS
#From elbow, we found k=5
k = 5
clusters = {} #dictionary to fill w clusters
np.random.seed(23) #fixes random seed for reproducibility

#intializes k=5 random centroids
for idx in range(k):
    center = (np.random.random((pca1.shape[1],))-1)
    points = []
    cluster = {
        'center' : center,
        'points' : []
    }
    clusters[idx] = cluster

#FUNCTION FOR EUCLIDEAN DISTANCE
def distance(p1,p2):
    return np.sqrt(np.sum((p1-p2)**2))

#CREATING ASSIGN FUNCTION
#assigning clusters--groups data points w their nearest center 
def assign_clusters(pca1, clusters):
    for idx in range(pca1.shape[0]):
        dist = []
        curr_x = pca1[idx]
        for i in range(k):
            dis = distance(curr_x,clusters[i]['center'])
            dist.append(dis)
        curr_cluster = np.argmin(dist)
        clusters[curr_cluster]['points'].append(curr_x)
    return clusters

#CREATING UPDATE FUNCTION
def update_clusters(pca1, clusters):
    for i in range(k):
        points = np.array(clusters[i]['points'])
        if points.shape[0] > 0:
            new_center = points.mean(axis =0)
            clusters[i]['center'] = new_center
            clusters[i]['points'] = []
    return clusters

#CREATE PREDICT FUNCTION
#function to predict cluster for data point based on final centroids
def pred_cluster(pca1, clusters):
    pred = []
    for i in range(pca1.shape[0]):
        dist = []
        for j in range(k):
            dist.append(distance(pca1[i],clusters[j]['center']))
        pred.append(np.argmin(dist))
    return pred

#LOOPING UNTIL CONVERGENCE/MAX ITERATIONS
max_iters = 100
for _ in range(max_iters):
    old_centers = [clusters[i]['center'].copy() for i in range(k)]
    clusters = assign_clusters(pca1, clusters)
    clusters = update_clusters(pca1, clusters)
    new_centers = [clusters[i]['center'] for i in range(k)]
    if np.allclose(old_centers, new_centers):
        break

pred = pred_cluster(pca1, clusters)


#PLOT W PREDICTED CLUSTER CENTERS
plt.figure(figsize=(20, 10)) #first controls width, second controls height
plt.scatter(
    pca1[:, 0],
    pca1[:, 1],
    c=pred,
    edgecolors="k",
    s=80,
)
#adding centers and their numbers
for i in clusters:
    center = clusters[i]['center']
    plt.scatter(center[0],center[1],marker = '*',c = 'red',s=200)
    plt.annotate(
        f"{i}",
        (center[0], center [1]),
        xytext = (6,4),
        textcoords = 'offset points',
        fontsize = 20
    )
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.grid(True, linestyle=":", alpha=0.6)
plt.show()

#MAKING A TABLE
results = pd.DataFrame({
    'Name': names, 
    'Cluster': pred
})
cluster_columns = {
    f'Cluster {i}': pd.Series(results[results['Cluster'] == i]['Name'].values)
    for i in range(k)
}
cluster_table = pd.DataFrame(cluster_columns).fillna('')
display(cluster_table)


# In[392]:


#NOW, let's use the built in package for analysis
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=5, random_state=42)
labels = kmeans.fit_predict(pca1)

#plotting it 
labels = kmeans.labels_           # Cluster assignment for each point
centroids = kmeans.cluster_centers_ # Coordinates of cluster centers
plt.figure(figsize=(20, 10)) #first controls width, second controls height
plt.scatter(
    pca1[:, 0],
    pca1[:, 1],
    c=labels,
    edgecolors="k",
    s=80,
)
for i in range(len(centroids)):
    center = centroids[i]
    plt.scatter(center[0],center[1],marker = '*',c = 'red', s = 200)
    plt.annotate(
        f"{i}",
        (center[0], center [1]),
        xytext = (6,4),
        textcoords = 'offset points',
        fontsize = 20
    )
plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
plt.grid(True, linestyle=":", alpha=0.6)

results = pd.DataFrame({
    'Name': names, 
    'Cluster': pred
})
cluster_columns = {
    f'Cluster {i}': pd.Series(results[results['Cluster'] == i]['Name'].values)
    for i in range(k)
}
cluster_table = pd.DataFrame(cluster_columns).fillna('')
display(cluster_table)

#print(labels)
#print(names)


# In[383]:


#Finding inertia for each model
#step-by-step
custom_centers = np.array([clusters[i]['center'] for i in range(k)])
custom_inertia = sum(
    np.sum((pca1[np.array(pred) == i] - custom_centers[i]) ** 2)
    for i in range(k)
)
#built in
kmeans = KMeans(n_clusters=5, random_state=23, n_init=10).fit(pca1)

print("My inertia: ", custom_inertia)
print("Scikit inertia: ", kmeans.inertia_)


# In[381]:


kmeans1 = KMeans(n_clusters=5, random_state=23, n_init=10).fit(responses1)


# In[ ]:




