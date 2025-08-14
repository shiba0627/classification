from sklearn.datasets import load_digits, load_iris
from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, precision_score# 評価指標
import matplotlib.pyplot as plt
import numpy as np

def main():
    digits = load_digits()
    digits_class_num = print_dataset_info(digits, 'digits')

    iris = load_iris()
    iris_class_num = print_dataset_info(iris, 'iris')

    # 交差検証, ロジスティック回帰
    cross_val_logistic(digits, ('digit, logistic'))
    cross_val_logistic(iris, ('iris, logistic'))

    # 交差検証, k-近傍法
    cross_val_knn(digits, 'digit, knn', class_num=digits_class_num)
    cross_val_knn(iris, 'iris, knn', class_num=iris_class_num)

def cross_val_logistic(dataset, title):
    model = LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', max_iter=200, random_state=123)
    #print(f'logistic-parameter:{model.get_params()}')
    #cv = KFold(n_splits=5, shuffle=True, random_state=0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(model, dataset.data, dataset.target, cv=cv)
    print(f"==={title}===")
    print(f"CV各分割精度: {scores}")
    print(f"平均精度: {np.mean(scores):.4f}")

def cross_val_knn(dataset, title, class_num):
    '''
    k-近傍法モデルを交差検証
    '''
    #訓練
    model = KNeighborsClassifier(n_neighbors=class_num)
    #print(f'knn-parameter:{model.get_params()}')
    #cv = KFold(n_splits=5, shuffle=True, random_state=0)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(model, dataset.data, dataset.target, cv=cv)
    print(f"==={title}===")
    print(f"各分割の正解率: {scores}")
    print(f"平均正解率: {np.mean(scores):.4f}")

def print_dataset_info(dataset, name):
    print(f"\n==== {name} ====")
    print(f"{name}.data.shape = {dataset.data.shape}")
    print(f"{name}.target.shape = {dataset.target.shape}")
    class_num = len(np.unique(dataset.target))
    print(f"{name} データセットのクラス数：{class_num}")
    return class_num




if __name__ == "__main__":
    main()