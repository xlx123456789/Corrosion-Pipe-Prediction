import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from catboost import CatBoostRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
import matplotlib.pyplot as plt
from skopt import BayesSearchCV
from skopt.space import Real, Integer
from skopt import gp_minimize
from functools import partial

# 1. 加载数据
file_path = 'pi.csv'  
data = pd.read_csv(file_path)

# 数据划分：特征列和目标列
X = data.iloc[:, :-1].values  # 特征列
y = data.iloc[:, -1].values  # 目标值列

# 划分训练集（80%）和独立测试集（20%）
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=15)

# 2. 定义贝叶斯优化搜索空间
catboost_space = [
    Real(0.01, 0.3, name='learning_rate', prior='log-uniform'),
    Integer(4, 10, name='depth'),
    Integer(100, 1000, name='iterations'),
    Real(1, 10, name='l2_leaf_reg'),
    Integer(32, 255, name='border_count')
]

extratrees_space = [
    Integer(50, 300, name='n_estimators'),
    Integer(4, 20, name='max_depth'),
    Integer(2, 10, name='min_samples_split'),
    Integer(1, 4, name='min_samples_leaf')
]


# 3. 定义目标函数 - 使用5折交叉验证的R2平均值
def objective_catboost(params, X, y):
    learning_rate, depth, iterations, l2_leaf_reg, border_count = params
    model = CatBoostRegressor(
        learning_rate=learning_rate,
        depth=depth,
        iterations=iterations,
        l2_leaf_reg=l2_leaf_reg,
        border_count=border_count,
        verbose=0
    )

    kf = KFold(n_splits=5, shuffle=False)
    r2_scores = []

    for train_index, val_index in kf.split(X):
        X_train_fold, X_val_fold = X[train_index], X[val_index]
        y_train_fold, y_val_fold = y[train_index], y[val_index]

        model.fit(X_train_fold, y_train_fold)
        val_pred = model.predict(X_val_fold)
        r2 = r2_score(y_val_fold, val_pred)
        r2_scores.append(r2)

    return -np.mean(r2_scores)  # 返回负值因为gp_minimize最小化目标函数


def objective_extratrees(params, X, y):
    n_estimators, max_depth, min_samples_split, min_samples_leaf = params
    model = ExtraTreesRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=15
    )

    kf = KFold(n_splits=5, shuffle=False)
    r2_scores = []

    for train_index, val_index in kf.split(X):
        X_train_fold, X_val_fold = X[train_index], X[val_index]
        y_train_fold, y_val_fold = y[train_index], y[val_index]

        model.fit(X_train_fold, y_train_fold)
        val_pred = model.predict(X_val_fold)
        r2 = r2_score(y_val_fold, val_pred)
        r2_scores.append(r2)

    return -np.mean(r2_scores)


# 4. 执行贝叶斯优化
print("Optimizing CatBoost...")
catboost_result = gp_minimize(
    partial(objective_catboost, X=X_train, y=y_train),
    catboost_space,
    n_calls=20,
    random_state=15
)

print("Optimizing ExtraTrees...")
extratrees_result = gp_minimize(
    partial(objective_extratrees, X=X_train, y=y_train),
    extratrees_space,
    n_calls=20,
    random_state=15
)

# 5. 使用最优参数创建模型
best_catboost = CatBoostRegressor(
    learning_rate=catboost_result.x[0],
    depth=catboost_result.x[1],
    iterations=catboost_result.x[2],
    l2_leaf_reg=catboost_result.x[3],
    border_count=catboost_result.x[4],
    verbose=0
)

best_extratrees = ExtraTreesRegressor(
    n_estimators=extratrees_result.x[0],
    max_depth=extratrees_result.x[1],
    min_samples_split=extratrees_result.x[2],
    min_samples_leaf=extratrees_result.x[3],
    random_state=15
)

# 打印最优参数
print("\nBest CatBoost parameters:")
print(f"Learning rate: {catboost_result.x[0]:.4f}")
print(f"Depth: {catboost_result.x[1]}")
print(f"Iterations: {catboost_result.x[2]}")
print(f"L2 leaf reg: {catboost_result.x[3]:.4f}")
print(f"Border count: {catboost_result.x[4]}")
print(f"Best CV R2: {-catboost_result.fun:.4f}")

print("\nBest ExtraTrees parameters:")
print(f"N estimators: {extratrees_result.x[0]}")
print(f"Max depth: {extratrees_result.x[1]}")
print(f"Min samples split: {extratrees_result.x[2]}")
print(f"Min samples leaf: {extratrees_result.x[3]}")
print(f"Best CV R2: {-extratrees_result.fun:.4f}")

# 6. 初始化一级学习器
base_models = {
    "CatBoost": best_catboost,
    "Gradient Boosting Machine (GBM)": GradientBoostingRegressor(random_state=15),
    "ExtraTrees": best_extratrees
}

# 3. 使用 K 折交叉验证生成一级学习器的预测结果
kf = KFold(n_splits=5, shuffle=False)
meta_features_train = np.zeros((len(X_train), len(base_models)))  # 一级学习器对训练集的预测
meta_features_test = np.zeros((len(X_test), len(base_models)))  # 一级学习器对测试集的平均预测

for model_idx, (model_name, model) in enumerate(base_models.items()):
    print(f"Training {model_name}...")
    test_predictions_per_fold = np.zeros((kf.get_n_splits(), len(X_test)))  # 存储每折的测试集预测结果

    for fold, (train_index, val_index) in enumerate(kf.split(X_train)):
        print(f"  Fold {fold + 1}/{kf.get_n_splits()}...")

        # 划分当前折的训练集和验证集
        X_train_fold, X_val_fold = X_train_scaled[train_index], X_train_scaled[val_index]
        y_train_fold, y_val_fold = y_train[train_index], y_train[val_index]

        # 训练一级学习器
        model.fit(X_train_fold, y_train_fold)

        # 验证集预测
        meta_features_train[val_index, model_idx] = model.predict(X_val_fold)

        # 测试集预测
        test_predictions_per_fold[fold] = model.predict(X_test_scaled)

    # 测试集预测：取每一折的预测结果平均值
    meta_features_test[:, model_idx] = np.mean(test_predictions_per_fold, axis=0)


class WeightedKNN(KNeighborsRegressor):
    def __init__(self, feature_weights=None):
        super().__init__()
        if feature_weights is None:
            feature_weights = [1.0] * 3
        self.feature_weights = feature_weights

    def fit(self, X, y):
        if self.feature_weights is not None:
            X = X * self.feature_weights
        return super().fit(X, y)

    def predict(self, X):
        if self.feature_weights is not None:
            X = X * self.feature_weights
        return super().predict(X)

weight_space = [
    Real(0, 1, name='w1'),
    Real(0, 1, name='w2'),
    Real(0, 1, name='w3')
]

def objective_weights(weights, meta_features, y_true):
    # 归一化权重（使和为1）
    weights = np.array(weights)
    weights = weights / np.sum(weights)
    # 内层交叉验证评估加权 KNN
    inner_kf = KFold(n_splits=5, shuffle=False)
    r2_scores = []
    for train_idx, val_idx in inner_kf.split(meta_features):
        X_tr, X_val = meta_features[train_idx], meta_features[val_idx]
        y_tr, y_val = y_true[train_idx], y_true[val_idx]
        knn = WeightedKNN(feature_weights=weights)
        knn.fit(X_tr, y_tr)
        y_pred = knn.predict(X_val)
        r2_scores.append(r2_score(y_val, y_pred))
    return -np.mean(r2_scores)  # 最小化负 R2

print("\nOptimizing feature weights for WeightedKNN...")
weight_result = gp_minimize(
    partial(objective_weights, meta_features=meta_features_train, y_true=y_train),
    weight_space,
    n_calls=30,
    random_state=15
)

# 最佳权重（归一化后）
best_weights = np.array(weight_result.x)
best_weights = best_weights / np.sum(best_weights)
print(f"\nBest normalized weights: {best_weights}")
print(f"Best validation R2 (negated loss): {-weight_result.fun:.4f}")


# 5. 使用 K 折交叉验证评估二级学习器
kf = KFold(n_splits=5, shuffle=False)  # 定义五折交叉验证
test_predictions_per_fold = np.zeros((kf.get_n_splits(), len(y_test)))  # 存储每折的测试集预测结果

for fold, (train_index, val_index) in enumerate(kf.split(meta_features_train)):
    print(f"Fold {fold + 1}/{kf.get_n_splits()}...")

    # 划分二级学习器的训练集和验证集
    X_meta_train_fold, X_meta_val_fold = meta_features_train[train_index], meta_features_train[val_index]
    y_meta_train_fold, y_meta_val_fold = y_train[train_index], y_train[val_index]

    # 训练加权 KNeighborsRegressor
    knn = WeightedKNN(feature_weights=best_weights)
    knn.fit(X_meta_train_fold, y_meta_train_fold)

    # 测试集预测
    test_predictions_per_fold[fold] = knn.predict(meta_features_test)

# 取每折的预测平均值作为最终的测试集预测结果
final_test_predictions = np.mean(test_predictions_per_fold, axis=0)

# 测试集评估
mse_test = mean_squared_error(y_test, final_test_predictions)
mae_test = mean_absolute_error(y_test, final_test_predictions)
r2_test = r2_score(y_test, final_test_predictions)

print(f"\nFinal Test Set Performance with Weighted KNN and Attention (5-Fold): ")
print(f"  MSE: {mse_test:.4f}")
print(f"  MAE: {mae_test:.4f}")
print(f"  R²: {r2_test:.4f}")

