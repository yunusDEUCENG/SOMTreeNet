import numpy as np
from sklearn.cluster import KMeans
from collections import defaultdict

# ----------------------------
# Self-Organizing Map (Mini SOM)
# ----------------------------
class MiniSOM:
    def __init__(self, som_width=2, som_height=2, input_dim=10, learning_rate=0.5):
        self.width = som_width
        self.height = som_height
        self.n_units = self.width * self.height
        self.input_dim = input_dim
        self.learning_rate = learning_rate
        self.weights = np.random.rand(self.n_units, input_dim)
        self.counts = np.zeros(self.n_units)
        self.cf_stats = [defaultdict(float) for _ in range(self.n_units)]

    def train(self, data, epochs=10):
        for _ in range(epochs):
            for x in data:
                bmu_index = self.find_bmu(x)
                self.weights[bmu_index] += self.learning_rate * (x - self.weights[bmu_index])

    def find_bmu(self, x):
        dists = np.linalg.norm(self.weights - x, axis=1)
        return np.argmin(dists)

    def update_cf(self, index, x):
        self.counts[index] += 1
        self.cf_stats[index]['N'] = self.counts[index]
        self.cf_stats[index]['LS'] = self.cf_stats[index].get('LS', 0) + x
        self.cf_stats[index]['SS'] = self.cf_stats[index].get('SS', 0) + np.square(x)

# ----------------------------
# SOM Tree Node
# ----------------------------
class SOMTreeNode:
    def __init__(self, input_dim, max_capacity=50, depth=0, max_depth=5, som_width=2, som_height=2):
        self.input_dim = input_dim
        self.max_capacity = max_capacity
        self.depth = depth
        self.max_depth = max_depth
        self.som_width = som_width
        self.som_height = som_height
        self.n_units = som_width * som_height

        # Her node 2x2 SOM içerir
        self.som = MiniSOM(som_width=som_width, som_height=som_height, input_dim=input_dim)
        
        # Her nöronun kendi datası ve varsa child'ı
        self.data = [[] for _ in range(self.n_units)]
        self.children = [None] * self.n_units

    def insert(self, x):
        bmu_index = self.som.find_bmu(x)
        self.data[bmu_index].append(x)
        self.som.update_cf(bmu_index, x)

        # 1. Kapasite dolarsa ve derinlik izin veriyorsa, yeni 2x2 SOM oluşturulur
        if len(self.data[bmu_index]) > self.max_capacity and self.depth < self.max_depth:
            if self.children[bmu_index] is None:
                # 2. KMeans++ ile 4 merkez seç
                new_data = np.array(self.data[bmu_index])
                kmeans = KMeans(n_clusters=self.n_units, init='k-means++', n_init=5).fit(new_data)
                init_centroids = kmeans.cluster_centers_

                # 3. Yeni child SOMTreeNode oluştur
                child = SOMTreeNode(input_dim=self.input_dim,
                                    max_capacity=self.max_capacity,
                                    depth=self.depth + 1,
                                    max_depth=self.max_depth,
                                    som_width=self.som_width,
                                    som_height=self.som_height)
                child.som.weights = init_centroids.copy()
                child.som.train(new_data, epochs=10)
                self.children[bmu_index] = child

                # 4. Mevcut verileri çocuğa aktar
                for xi in self.data[bmu_index]:
                    child.insert(xi)
                self.data[bmu_index] = []

        # 5. Eğer zaten bir child varsa, veriyi oraya aktar
        elif self.children[bmu_index] is not None:
            self.children[bmu_index].insert(x)

# ----------------------------
# SOMTreeNet Ana Sınıf
# ----------------------------
class SOMTreeNet:
    def __init__(self, input_dim=10, capacity=50, max_depth=5, som_width=2, som_height=2):
        self.root = SOMTreeNode(input_dim=input_dim,
                                max_capacity=capacity,
                                depth=0,
                                max_depth=max_depth,
                                som_width=som_width,
                                som_height=som_height)

    def fit(self, data):
        for x in data:
            self.root.insert(x)


    def predict(self, x, path=None):
        if path is None:
            path = []

        bmu_index = self.som.find_bmu(x)
        path.append((self.depth, bmu_index))

        if self.children[bmu_index] is None:
            return {
                'final_depth': self.depth,
                'bmu_index': bmu_index,
                'path': path,
                'cf_stats': self.som.cf_stats[bmu_index]
            }
        else:
            return self.children[bmu_index].predict(x, path)

    def get_tree_structure(self, indent=0):
        prefix = "  " * indent
        structure = f"{prefix}Node (depth={self.depth})\n"
        for i in range(self.n_units):
            structure += f"{prefix}  ├─ Neuron {i} | Data Count: {len(self.data[i])}"
            if self.children[i] is not None:
                structure += " → Child\n"
                structure += self.children[i].get_tree_structure(indent + 2)
            else:
                structure += "\n"
        return structure

    def predict(self, x):
        return self.root.predict(x)

    def get_tree_structure(self):
        return self.root.get_tree_structure()

    def insert_supervised(self, x, y):
        bmu_index = self.som.find_bmu(x)
        self.data[bmu_index].append((x, y))
        self.som.update_cf(bmu_index, x)

        if len(self.data[bmu_index]) > self.max_capacity and self.depth < self.max_depth:
            if self.children[bmu_index] is None:
                points = np.array([pt[0] for pt in self.data[bmu_index]])
                labels = [pt[1] for pt in self.data[bmu_index]]
                kmeans = KMeans(n_clusters=self.n_units, init='k-means++', n_init=5).fit(points)
                init_centroids = kmeans.cluster_centers_

                child = SOMTreeNode(input_dim=self.input_dim,
                                    max_capacity=self.max_capacity,
                                    depth=self.depth + 1,
                                    max_depth=self.max_depth,
                                    som_width=self.som_width,
                                    som_height=self.som_height)
                child.som.weights = init_centroids.copy()
                child.som.train(points, epochs=10)
                self.children[bmu_index] = child

                for (xi, yi) in self.data[bmu_index]:
                    child.insert_supervised(xi, yi)
                self.data[bmu_index] = []
        elif self.children[bmu_index] is not None:
            self.children[bmu_index].insert_supervised(x, y)

    def find_leaf_node(self, x, path=None):
        if path is None:
            path = []

        bmu_index = self.som.find_bmu(x)
        path.append((self.depth, bmu_index))

        if self.children[bmu_index] is None:
            return self.data[bmu_index], path
        else:
            return self.children[bmu_index].find_leaf_node(x, path)

    def fit_supervised(self, X, y):
        for xi, yi in zip(X, y):
            self.root.insert_supervised(xi, yi)

    def predict_supervised(self, x, mode='classification'):
        leaf_data, path = self.root.find_leaf_node(x)

        if not leaf_data:
            return None  # Veri yoksa tahmin yapılamaz

        X_leaf = np.array([item[0] for item in leaf_data])
        y_leaf = np.array([item[1] for item in leaf_data])

        # --- Classification ---
        if mode == 'classification':
            from collections import Counter
            label_counts = Counter(y_leaf)
            most_common = label_counts.most_common(1)[0]
            total = sum(label_counts.values())
            class_proba = {k: v / total for k, v in label_counts.items()}
            return {
                'prediction': most_common[0],
                'probabilities': class_proba,
                'path': path
            }

        # --- Regression ---
        elif mode == 'regression':
            dists = np.linalg.norm(X_leaf - x, axis=1)
            dists = np.maximum(dists, 1e-8)  # sıfıra bölünmeyi engelle
            weights = 1 / dists
            weighted_avg = np.dot(weights, y_leaf) / np.sum(weights)
            return {
                'prediction': weighted_avg,
                'path': path
            }

        else:
            raise ValueError("mode must be 'classification' or 'regression'")


