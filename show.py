import matplotlib.pyplot as plt
from sklearn.datasets import load_iris

# digits データセットを読み込み
digits = load_iris()

# 最初の画像とラベルを表示
plt.imshow(digits.images[0], cmap=plt.cm.gray_r, interpolation='nearest')
plt.title(f"Label: {digits.target[0]}")
plt.show()