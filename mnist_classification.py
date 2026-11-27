"""
Handwritten Digit Classification on MNIST
5つの機械学習アルゴリズムを用いたMNIST手書き数字画像の多クラス分類比較実験
"""

import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

warnings.filterwarnings("ignore")

# ==========================================
# 1. 実験設定・データ準備
# ==========================================
# 乱数シードとサンプル数の設定（全データで実行する場合は N_TRAIN=60000 に変更）
RANDOM_STATE = 42
N_TRAIN = 20000
N_TEST = 10000
N_GRID = 5000

print("Loading MNIST dataset...")
mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
X_all = mnist.data.astype(np.float32) / 255.0  # [0, 1] に正規化
y_all = mnist.target.astype(int)

# 元のクラス比率を維持して Train / Test に分割
X_train_full, X_test_full = X_all[:60000], X_all[60000:]
y_train_full, y_test_full = y_all[:60000], y_all[60000:]

if N_TRAIN < 60000:
    X_train, _, y_train, _ = train_test_split(
        X_train_full, y_train_full, train_size=N_TRAIN, stratify=y_train_full, random_state=RANDOM_STATE
    )
else:
    X_train, y_train = X_train_full, y_train_full

if N_TEST < 10000:
    X_test, _, y_test, _ = train_test_split(
        X_test_full, y_test_full, train_size=N_TEST, stratify=y_test_full, random_state=RANDOM_STATE
    )
else:
    X_test, y_test = X_test_full, y_test_full

# グリッドサーチ用のサブセット（テストデータは一切使用しない）
X_grid, _, y_grid, _ = train_test_split(
    X_train, y_train, train_size=N_GRID, stratify=y_train, random_state=RANDOM_STATE
)

print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}, Grid subset shape: {X_grid.shape}")

# ==========================================
# 2. サンプル画像の可視化
# ==========================================
fig, axes = plt.subplots(2, 5, figsize=(10, 4.5))
for digit in range(10):
    idx = np.where(y_train == digit)[0][0]
    ax = axes[digit // 5, digit % 5]
    ax.imshow(X_train[idx].reshape(28, 28), cmap="gray")
    ax.set_title(f"Label: {digit}", fontsize=11)
    ax.axis("off")
plt.suptitle("Sample Images from MNIST Dataset", fontsize=13)
plt.tight_layout()
plt.show()

# ==========================================
# 3. モデル定義とハイパーパラメータ探索・評価
# ==========================================
models_and_params = {
    "Logistic Regression": (
        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        {"C": [0.01, 0.1, 1.0, 10.0]},
    ),
    "k-NN": (
        KNeighborsClassifier(n_jobs=-1),
        {"n_neighbors": [3, 5, 7], "weights": ["uniform", "distance"]},
    ),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        {"max_depth": [10, 15, 20, None], "min_samples_leaf": [1, 5]},
    ),
    "Random Forest": (
        RandomForestClassifier(n_jobs=-1, random_state=RANDOM_STATE),
        {"n_estimators": [100, 200], "max_features": ["sqrt", "log2"]},
    ),
    "SVM (RBF)": (
        SVC(kernel="rbf", random_state=RANDOM_STATE),
        {"C": [1, 10], "gamma": ["scale", 0.02]},
    ),
}

results = []
best_estimators = {}
predictions = {}

for name, (estimator, param_grid) in models_and_params.items():
    print(f"\n--- Running GridSearchCV for {name} ---")
    
    # グリッドサーチによる最適パラメータの探索
    grid_search = GridSearchCV(
        estimator=estimator,
        param_grid=param_grid,
        cv=3,
        scoring="accuracy",
        n_jobs=-1,
    )
    grid_search.fit(X_grid, y_grid)
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    print(f"Best Params: {best_params} (CV Score: {grid_search.best_score_:.4f})")

    # 最適パラメータを用いて学習データ全体で再学習
    start_time = time.time()
    best_model.fit(X_train, y_train)
    train_time = time.time() - start_time

    # 学習データおよびテストデータでの精度評価
    train_acc = accuracy_score(y_train, best_model.predict(X_train))
    y_pred = best_model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    best_estimators[name] = best_model
    predictions[name] = y_pred

    results.append({
        "Model": name,
        "Best Params": str(best_params),
        "Train Accuracy": round(train_acc, 4),
        "Test Accuracy": round(test_acc, 4),
        "Gap (Train - Test)": round(train_acc - test_acc, 4),
        "Fit Time [s]": round(train_time, 2),
    })

# ==========================================
# 4. 実験結果の比較表示
# ==========================================
df_results = pd.DataFrame(results).sort_values(by="Test Accuracy", ascending=False).reset_index(drop=True)
print("\n=== Evaluation Summary ===")
print(df_results.to_string(index=False))

# 学習精度とテスト精度の比較棒グラフ
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(df_results))
width = 0.35

rects1 = ax.bar(x - width / 2, df_results["Train Accuracy"], width, label="Train Accuracy", color="#4C72B0")
rects2 = ax.bar(x + width / 2, df_results["Test Accuracy"], width, label="Test Accuracy", color="#DD8452")

ax.set_ylabel("Accuracy")
ax.set_title("Train vs Test Accuracy by Model")
ax.set_xticks(x)
ax.set_xticklabels(df_results["Model"])
ax.set_ylim(0.75, 1.03)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.6)

for rect in rects1:
    ax.annotate(f"{rect.get_height():.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)
for rect in rects2:
    ax.annotate(f"{rect.get_height():.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, rect.get_height()),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8.5)

plt.tight_layout()
plt.show()

# ==========================================
# 5. 混同行列（Confusion Matrix）と誤分類サンプルの可視化
# ==========================================
# 全モデルの混同行列を比較
fig, axes = plt.subplots(1, len(df_results), figsize=(22, 4))
for ax, model_name in zip(axes, df_results["Model"]):
    cm = confusion_matrix(y_test, predictions[model_name])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{model_name}\n(Acc: {df_results.loc[df_results['Model'] == model_name, 'Test Accuracy'].values[0]:.4f})")

plt.tight_layout()
plt.show()

# 最高精度モデルの誤分類サンプルを表示
top_model_name = df_results.iloc[0]["Model"]
top_preds = predictions[top_model_name]
misclassified_idx = np.where(y_test != top_preds)[0]

print(f"\nTotal misclassified samples ({top_model_name}): {len(misclassified_idx)} / {len(y_test)}")

fig, axes = plt.subplots(2, 5, figsize=(11, 5))
for i, ax in enumerate(axes.flat):
    idx = misclassified_idx[i]
    ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
    ax.set_title(f"True: {y_test[idx]} / Pred: {top_preds[idx]}", color="crimson", fontsize=10.5)
    ax.axis("off")

plt.suptitle(f"Misclassified Examples by {top_model_name}", fontsize=13)
plt.tight_layout()
plt.show()
