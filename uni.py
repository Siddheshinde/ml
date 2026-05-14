import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix

# LOAD
data = load_breast_cancer()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['target'] = data.target

# GRAPHS
df.hist(figsize=(10,20)); plt.show()
sns.heatmap(df.corr()); plt.show()
sns.scatterplot(x=df.iloc[:,0], y=df.iloc[:,1], hue=df['target']); plt.show()

# DATA
X = df.drop("target", axis=1)
y = df["target"]
print(X.shape[1])

# SPLIT + SCALE
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)