# tests/test_training.py
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import pandas as pd

def test_logreg_on_iris_f1():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    m = LogisticRegression(max_iter=1000, solver="lbfgs", multi_class="auto")
    m.fit(Xtr, ytr)
    f1 = f1_score(yte, m.predict(Xte), average="weighted")
    assert f1 >= 0.85  # soglia tranquilla per Iris