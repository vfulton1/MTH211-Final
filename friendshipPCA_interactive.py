import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
BOLD = '\033[1m'
END = '\033[0m'

#making it interactive by asking the user the questions and plotting them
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


scaler = StandardScaler() #this standardizes the features
X_scaled = scaler.fit_transform(X)

# this makes the PCA 2 dimensional so we can display it on a 2-axis graph
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)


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