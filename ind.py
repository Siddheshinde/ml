# ================= DECISION TREE =================
from sklearn.tree import DecisionTreeClassifier, plot_tree
model = DecisionTreeClassifier()
plot_tree(model); plt.show()

# ================= SVM =================
from sklearn.svm import SVC
model = SVC(kernel='rbf')

# ================= KNN =================
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier()

# ================= RANDOM FOREST =================
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
print(model.feature_importances_)

# ================= ADABOOST =================
from sklearn.ensemble import AdaBoostClassifier
model = AdaBoostClassifier()

# ================= GRADIENT BOOSTING =================
from sklearn.ensemble import GradientBoostingClassifier
model = GradientBoostingClassifier()

# ================= CATBOOST =================
from catboost import CatBoostClassifier
model = CatBoostClassifier(verbose=0)

# ================= LDA =================
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
model = LinearDiscriminantAnalysis()

X_lda = model.fit_transform(X_train, y_train)
plt.scatter(X_lda[:,0], X_lda[:,0], c=y_train); plt.show()

# ================= LINEAR REGRESSION =================
from sklearn.linear_model import LinearRegression
model = LinearRegression()

# ================= KMEANS =================
from sklearn.cluster import KMeans
model = KMeans(n_clusters=2)

plt.scatter(X[:,0], X[:,1], c=y_pred); plt.show()
print("Inertia:", model.inertia_)

# ================= K-MODES =================
from kmodes.kmodes import KModes
model = KModes(n_clusters=2)

# ================= PCA =================
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_train = pca.fit_transform(X_train)
X_test = pca.transform(X_test)

print("PCA Var:", pca.explained_variance_ratio_)
plt.scatter(X_train[:,0], X_train[:,1], c=y_train); plt.show()

# ================= SVD =================
from sklearn.decomposition import TruncatedSVD
svd = TruncatedSVD(n_components=2)
X_train = svd.fit_transform(X_train)
X_test = svd.transform(X_test)

print("SVD Var:", svd.explained_variance_ratio_)
plt.scatter(X_train[:,0], X_train[:,1], c=y_train); plt.show()





# ================= COMMON PART (FOR ALL MODELS) =================
from sklearn.metrics import accuracy_score, confusion_matrix, mean_squared_error, r2_score

model.fit(X_train,y_train)
y_pred = model.predict(X_test)

# Classification
print("Accuracy:", accuracy_score(y_test,y_pred))
sns.heatmap(confusion_matrix(y_test,y_pred), annot=True, fmt='d'); plt.show()

# Regression
print("MSE:", mean_squared_error(y_test,y_pred))
print("R2:", r2_score(y_test,y_pred))
plt.scatter(y_test,y_pred); plt.show()

# Clustering (KMeans / KModes)
# y_pred = model.fit_predict(X)
# plt.scatter(X[:,0], X[:,1], c=y_pred); plt.show()