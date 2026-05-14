# ================= DECISION TREE =================
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

model = DecisionTreeClassifier()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("DT Accuracy:", accuracy_score(y_test,y_pred))
sns.heatmap(confusion_matrix(y_test,y_pred), annot=True, fmt='d'); plt.show()
plot_tree(model); plt.show()


# ================= SVM =================
from sklearn.svm import SVC

model = SVC(kernel='rbf')
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("SVM Accuracy:", accuracy_score(y_test,y_pred))
sns.heatmap(confusion_matrix(y_test,y_pred), annot=True, fmt='d'); plt.show()


# ================= RANDOM FOREST =================
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("RF Accuracy:", accuracy_score(y_test,y_pred))
sns.heatmap(confusion_matrix(y_test,y_pred), annot=True, fmt='d'); plt.show()


# ================= ADABOOST =================
from sklearn.ensemble import AdaBoostClassifier

model = AdaBoostClassifier()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("ADA Accuracy:", accuracy_score(y_test,y_pred))
sns.heatmap(confusion_matrix(y_test,y_pred), annot=True, fmt='d'); plt.show()


# ================= LINEAR REGRESSION =================
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

model = LinearRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("MSE:", mean_squared_error(y_test,y_pred))
print("R2:", r2_score(y_test,y_pred))
plt.scatter(y_test,y_pred); plt.show()


# ================= KMEANS =================
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

X_k = df.drop("target", axis=1)
X_k = StandardScaler().fit_transform(X_k)

model = KMeans(n_clusters=2)
y_pred = model.fit_predict(X_k)

plt.scatter(X_k[:,0], X_k[:,1], c=y_pred); plt.show()
print("Inertia:", model.inertia_)
print("Silhouette:", silhouette_score(X_k,y_pred))
print("Centers:\n", model.cluster_centers_)


# ================= PCA =================
from sklearn.decomposition import PCA

pca = PCA(n_components=2)
X_train_p = pca.fit_transform(X_train)
X_test_p = pca.transform(X_test)

print("PCA Variance:", pca.explained_variance_ratio_)
plt.scatter(X_train_p[:,0], X_train_p[:,1], c=y_train); plt.show()


# ================= SVD =================
from sklearn.decomposition import TruncatedSVD

svd = TruncatedSVD(n_components=2)
X_train_s = svd.fit_transform(X_train)
X_test_s = svd.transform(X_test)

print("SVD Variance:", svd.explained_variance_ratio_)
plt.scatter(X_train_s[:,0], X_train_s[:,1], c=y_train); plt.show()


# ================= LDA =================
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

model = LinearDiscriminantAnalysis()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)

print("LDA Accuracy:", accuracy_score(y_test,y_pred))
sns.heatmap(confusion_matrix(y_test,y_pred), annot=True, fmt='d'); plt.show()

X_lda = model.fit_transform(X_train, y_train)
plt.scatter(X_lda[:,0], X_lda[:,0], c=y_train); plt.show()