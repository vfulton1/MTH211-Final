#!/usr/bin/env python
# coding: utf-8

# In[1]:


#NOTE: This code was made in jupyter lab, and we recommend it be used as a 
#compiler for the readability of tables/ charts

#First, we will import the required packages
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.decomposition import PCA
from IPython.display import display
BOLD = '\033[1m'
END = '\033[0m'

#k-means:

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
idx2 = val2.argsort()[::-1] #i inserted lines 59-61 by copy-pasting from directly above because it was giving me errors 
valsort2 = val2[idx1] # don't really understand what's happening here, so idk if i messed the data up
vecsort2 = vec2[:,idx1] #please let me know if this was ok/needs to be changed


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


#In[275]:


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

inertias = []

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
display(cluster_table) #display doesn't work in thonny, just prints...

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



#generating the 4 types of dendrograms using the data from the complete matrix
for methods in ['ward', 'complete', 'average', 'single']:
    linked = linkage(scores1, method=methods)
    plt.figure(figsize=(10, 5))
    dendrogram(linked, labels=names, orientation='top', distance_sort='descending', show_leaf_counts=False)
    plt.title("Dendrogram")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.show()

#generating the 4 types of dendrograms using the data from the previously created PCA graph
for methods in ['ward', 'complete', 'average', 'single']:
    linked = linkage(pca1, method=methods)
    plt.figure(figsize=(10, 5))
    dendrogram(linked, labels=names, orientation='top', distance_sort='descending', show_leaf_counts=False)
    plt.title("Dendrogram")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.show()


#the interactive generation of PCA display:
user_response = input("Do you want to plot youself on the PCA? y/n ").lower()
if user_response == "y":
    print("Thank you for taking our quiz! Please answer the following questions with numbers 1-5 or else our friendship matchmaking cannot work :(")
    print()
    q1 = input(BOLD + "How introverted or extroverted are you?" + END + "\n 1-- very introverted \n 2-- somewhat introverted \n 3-- ambivert \n 4-- somewhat extroverted \n 5-- very extroverted \n")
    print()
    q2 = input(BOLD + "How much do you like improv comedy?" + END + "\n 1-- I wouldn't be caught dead at an improv comedy show. \n 2-- I don't like improv. \n 3-- I get it I guess. \n 4-- Yeah, I think that's funny, and I like it. \n 5-- I love improv so, so much. I WOULD be caught ALIVE at an improv showcase. \n")
    print()
    q3 = input(BOLD + "How much do you like math?" + END + "\n 1-- I don't like math at all. Numbers are so useless. \n 2-- I don't like math. \n 3-- I understand why math is taught in schools. \n 4-- I think math is interesting. \n 5-- I love math. Give me a problem, give me some numbers, and I'll have the best day ever. \n")
    print()
    q4 = input(BOLD + "How many stars would you give to Ariana Grande? (1-5) \n" + END)
    print()
    q5 = input(BOLD + "How many stars would you give to Harry Styles? (1-5) \n" + END)
    print()
    q6 = input(BOLD + "How many stars would you give to meat (the food group) ((if you are vegetarian you can just pick 1)) (((Unless you are vegetarian but really like meat or aren't vegetarian but hate meat))). (1-5) \n" + END)
    print()
    q7 = input(BOLD + "Do you believe in ghosts?" + END + "\n 1-- Not at all, ghosts are obviously made up \n 2-- I don't think so \n 3-- I could possibly believe in ghosts, if I encountered one \n 4-- I think they probably exist \n 5-- I have literally seen a ghost and I KNOW that they're real \n")
    print()
    q8 = input(BOLD + "Are you good at sports? (Unrelated to how much you like them)." + END + "\n 1-- I am quite bad at sports, I will lose. \n 2-- I'm not very good at sports. \n 3-- I can hold my own. \n 4-- I feel comfortable in a sports game. \n 5-- I am very good at sports. I often win at sports. \n")
    print()
    q9 = input(BOLD + "How much do you like sports? (Unrelated to your skill level)" + END + " \n 1-- I hate sports so much. I don't think they should exist. \n 2-- I don't really like sports. \n 3-- I am completely neutral about the topic of sport. \n 4-- Yeah, I like sports. \n 5-- I love sports so much! They are a big interest of mine. \n")
    print()
    q10 = input(BOLD + "Rate the color orange (1-5) \n" + END)
    print()
    q11 = input(BOLD + "Rate the flavor orange (1-5) \n" + END)
    print()
    q12 = input(BOLD + "Do you like carrots?" + END + "\n 1-- I am a war criminal in Carrot Town. \n 2-- No, not really. \n 3-- I am impartial to carrots. \n 4-- Yeah, I like carrots. \n 5-- I am the mayor of Carrot Town. \n")
    print()
    q13 = input(BOLD + "How do you feel about being barefoot?" + END + "\n 1-- I despise being barefoot and/or am intolerant of the sight of other people's feet \n 2-- Ugh... kinda weird \n 3-- I can get behind it in certain situations \n 4-- I enjoy being barefoot \n 5-- I would be barefoot 24/7 if possible \n")
    print()
    q14 = input(BOLD + "Place yourself between Instagram (1) and TikTok (5) \n" + END)
    print()
    q15 = input(BOLD + "Place yourself between straight (1) and lesbian (5) \n" + END)
    print()
    q16 = input(BOLD + "Focaccia? (1-5) \n" + END)
    print()
    q17 = input(BOLD + "Matcha? (1-5) \n" + END)
    print()
    q18 = input(BOLD + "The Cha-cha? (1-5) \n" + END) 
    print()
    q19 = input(BOLD + "Rate the primary colors (as a unit). (1-5) \n" + END)
    print()
    q20 = input(BOLD + "Rate the secondary colors (as a unit). (1-5) \n" + END)

    names = ['Kailei Leo-Farol','Sara','Violet McAuliffe','annelise','Erin Barthe','Sahvanna Nunez','Leila Suess','Kylie','pascale','Levi Angert','Alexandra Zook','cb','Vivian Fulton','Etta Singer','Amelia Couvares','Amelia Sutphin Jones','Suner','Stella Guardado','Mary Rousakis','cali','Smilka Apodaca','ava','Viv','Maddy','Nora Ryan','Emma Moyle','Erin','Mo Armstrong','Elizabeth Nahstoll','Avery Jessen','Keira Quinn','Iris Wedemeyer','Elena','Lola Roganovic','Owen','liyana','Amelia','Greta Spitz','Kathryn Edmonds','Aranza Torres','Bisabella Beston-Bapulong','Bitna','alma warmoth','Rhea','Chloë Myers','zoe robinson','Aiden','Eleanor Kaplan','Hallie','faith kwon','Sarah Formica','Avery Johnson','Whitin / Sox','Charlotte Thackeray','Charlotte Bowe','eloise','Emily Bernstein','Sydney Fair','libby','Mari Ramos','Sam Rockrohr','Tatum','Lucy','Tanisha Chetty','Franny','Luka roganovic','Kait','Mari Fellenbaum','Ines Sison','Daniela Elias-da Silva','Liv','Rinny','Dahlia','Brendan','Justin','Wrenna Khalid-Bossie', 'YOU']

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
        [q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12, q13, q14, q15, q16, q17, q18, q19, q20],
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

    # adding names!! so we can see who's who
    #should include an image of graph w and w/o names, can just comment this section out for w/o names
    for i, (x_val, y_val) in enumerate(X_pca):
      plt.annotate(
          f"{names[i]}", (x_val, y_val), xytext=(6, 4), textcoords="offset points"
      )

    plt.title("Friendship PCA")
    plt.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.show()

