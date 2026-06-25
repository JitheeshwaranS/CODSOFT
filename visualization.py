import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/Titanic-Dataset.csv")

plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df)

plt.title("Titanic Survival Distribution")
plt.xlabel("Survived")
plt.ylabel("Count")
plt.savefig("results/survival_distribution.png")

plt.show()