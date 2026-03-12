import numpy as np
from collections import Counter
class KNN:
    def __init__(self, k=3,task = 'classification',distance_matrics = 'euclidean',p =2, weighted=None):
        self.k = k
        self.task = task
        self.distance_matrics = distance_matrics
        self.p = p
        self.weighted = weighted
        self.X_train = None
        self.y_train = None
    def fit(self, X, y):
        self.X_train = np.array(X,dtype=np.float64)
        self.y_train = np.array(y)
        return self
    def _compute_distance(self,x1,x2):
        if self.distance_matrics == 'euclidean':
            return np.sqrt(np.sum((x1 - x2) ** 2))
        else:
            ValueError("Unsupported distance metric")
    def _get_neighbors(self, x):
        distances = np.array([self._compute_distance(x, x_train) for x_train in self.X_train])
        distance_indices = np.argsort(distances)[:self.k]
        distance_labels = self.y_train[distance_indices]
        return distance_labels, distance_labels
    def _predict_single(self,x):
        distances,indices = self._get_neighbors(x)
        neighbor_labels = self.y_train[indices]
        if self.task == 'classification':
            return self._classify(distances,neighbor_labels)
        else:
            ValueError("Unsupported task")
    def _classify(self,distances,neighbor_labels):
          if self.weighted:
            # Weighted vote: weight = 1 / (distance + epsilon)
            weights = 1.0 / (distances + 1e-10)
            vote_counts = {}
            for label, weight in zip(neighbor_labels, weights):
                vote_counts[label] = vote_counts.get(label, 0) + weight
            return max(vote_counts, key=vote_counts.get)
          else:
            # Simple majority vote
            counter = Counter(neighbor_labels)
            return counter.most_common(1)[0][0]
    def predict(self, X):
        X = np.array(X,dtype=np.float64)
        return np.array([self._predict_single(x) for x in X])
    def _accuracy(self,y_true,y_pred):
        return np.mean(y_true == y_pred)

