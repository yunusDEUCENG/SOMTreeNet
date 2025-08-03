if __name__ == "__main__":
    from sklearn.datasets import make_blobs
    X, _ = make_blobs(n_samples=300, centers=4, n_features=10, random_state=42)

    model = SOMTreeNet(input_dim=10, capacity=20, max_depth=3)
    model.fit(X)

    # predict
    sample = X[0]
    result = model.predict(sample)
    print("Prediction Path:", result['path'])
    print("Leaf CF Stats:", result['cf_stats'])

    # tree structure
    print("Tree Structure:")
    print(model.get_tree_structure())


from sklearn.datasets import make_classification

X, y = make_classification(n_samples=500, n_features=10, n_classes=3, random_state=42)
model = SOMTreeNet(input_dim=10, capacity=20, max_depth=3)
model.fit_supervised(X, y)

result = model.predict_supervised(X[0], mode='classification')
print("Predicted class:", result['prediction'])
print("Probabilities:", result['probabilities'])



from sklearn.datasets import make_regression

Xr, yr = make_regression(n_samples=500, n_features=10, noise=0.1, random_state=42)
model_r = SOMTreeNet(input_dim=10, capacity=20, max_depth=3)
model_r.fit_supervised(Xr, yr)

res = model_r.predict_supervised(Xr[0], mode='regression')
print("Predicted value:", res['prediction'])




from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# MNIST-like 8x8 digits dataset
digits = load_digits()
X = digits.data  # (n_samples, 64)
y = digits.target

# Normalizasyon
X = StandardScaler().fit_transform(X)

# Train-test böl
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# SOMTreeNet modeli
model = SOMTreeNet(input_dim=64, capacity=15, max_depth=4)
model.fit_supervised(X_train, y_train)

# Test tahmini
result = model.predict_supervised(X_test[0], mode='classification')
print("Tahmin:", result['prediction'])
print("Gerçek:", y_test[0])
