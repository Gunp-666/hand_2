import numpy as np
import pandas as pd
from collections import Counter
import pickle
import random

class DecisionTreeNode:
    """决策树节点类"""
    def __init__(self):
        self.is_leaf = False
        self.class_label = None
        self.split_feature = None
        self.split_threshold = None
        self.left_child = None
        self.right_child = None

class DecisionTree:
    """决策树类"""
    def __init__(self, max_depth=6, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        
    def compute_gini(self, y):
        """计算基尼不纯度"""
        if len(y) == 0:
            return 0
        
        classes, counts = np.unique(y, return_counts=True)
        probabilities = counts / len(y)
        gini = 1 - np.sum(probabilities ** 2)
        return gini
    
    def find_best_split(self, X, y, feature_indices):
        """寻找最佳分裂点"""
        best_gini = float('inf')
        best_feature = None
        best_threshold = None
        
        for feature_idx in feature_indices:
            # 获取该特征的所有唯一值
            unique_values = np.unique(X[:, feature_idx])
            
            for threshold in unique_values:
                # 分裂数据
                left_mask = X[:, feature_idx] <= threshold
                right_mask = ~left_mask
                
                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue
                
                # 计算加权基尼不纯度
                left_gini = self.compute_gini(y[left_mask])
                right_gini = self.compute_gini(y[right_mask])
                
                weighted_gini = (np.sum(left_mask) * left_gini + 
                               np.sum(right_mask) * right_gini) / len(y)
                
                if weighted_gini < best_gini:
                    best_gini = weighted_gini
                    best_feature = feature_idx
                    best_threshold = threshold
        
        return best_feature, best_threshold, best_gini
    
    def build_tree(self, X, y, feature_indices, depth=0):
        """递归构建决策树"""
        node = DecisionTreeNode()
        
        # 终止条件
        if (depth >= self.max_depth or 
            len(np.unique(y)) == 1 or 
            len(y) < self.min_samples_split or
            self.compute_gini(y) < 0.1):
            
            node.is_leaf = True
            node.class_label = Counter(y).most_common(1)[0][0]
            return node
        
        # 寻找最佳分裂
        best_feature, best_threshold, best_gini = self.find_best_split(X, y, feature_indices)
        
        if best_feature is None:
            node.is_leaf = True
            node.class_label = Counter(y).most_common(1)[0][0]
            return node
        
        # 设置分裂参数
        node.split_feature = best_feature
        node.split_threshold = best_threshold
        
        # 分裂数据
        left_mask = X[:, best_feature] <= best_threshold
        right_mask = ~left_mask
        
        # 递归构建子树
        node.left_child = self.build_tree(X[left_mask], y[left_mask], feature_indices, depth + 1)
        node.right_child = self.build_tree(X[right_mask], y[right_mask], feature_indices, depth + 1)
        
        return node
    
    def fit(self, X, y, feature_indices=None):
        """训练决策树"""
        if feature_indices is None:
            feature_indices = list(range(X.shape[1]))
        
        self.root = self.build_tree(X, y, feature_indices)
    
    def predict_single(self, x):
        """预测单个样本"""
        current = self.root
        
        while not current.is_leaf:
            if x[current.split_feature] <= current.split_threshold:
                current = current.left_child
            else:
                current = current.right_child
        
        return current.class_label
    
    def predict(self, X):
        """预测多个样本"""
        return np.array([self.predict_single(x) for x in X])

class RandomForest:
    """随机森林类"""
    def __init__(self, n_trees=100, max_depth=6, n_features=8, random_state=42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.n_features = n_features
        self.random_state = random_state
        self.trees = []
        self.feature_indices_list = []
        self.scaler_params = None
        
    def bootstrap_sample(self, X, y):
        """自助采样"""
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]
    
    def random_feature_selection(self, n_total_features):
        """随机特征选择"""
        return np.random.choice(n_total_features, self.n_features, replace=False)
    
    def scale_features(self, X, fit=True):
        """特征缩放到0-10范围（与MATLAB版本一致）"""
        if fit:
            # 训练时计算缩放参数
            self.scaler_params = {
                'min_vals': np.min(X, axis=0),
                'max_vals': np.max(X, axis=0)
            }
            range_vals = self.scaler_params['max_vals'] - self.scaler_params['min_vals']
            range_vals[range_vals == 0] = 1  # 避免除零
            self.scaler_params['range_vals'] = range_vals
        
        # 应用缩放
        X_scaled = (X - self.scaler_params['min_vals']) / self.scaler_params['range_vals'] * 10
        return X_scaled
    
    def fit(self, X, y):
        """训练随机森林"""
        np.random.seed(self.random_state)
        random.seed(self.random_state)
        
        print(f"训练随机森林: {self.n_trees}棵树, 最大深度={self.max_depth}, 随机特征数={self.n_features}")
        
        # 特征缩放
        X_scaled = self.scale_features(X, fit=True)
        
        self.trees = []
        self.feature_indices_list = []
        
        for i in range(self.n_trees):
            if (i + 1) % 20 == 0:
                print(f"训练第 {i+1}/{self.n_trees} 棵树...")
            
            # 自助采样
            X_bootstrap, y_bootstrap = self.bootstrap_sample(X_scaled, y)
            
            # 随机特征选择
            feature_indices = self.random_feature_selection(X.shape[1])
            
            # 训练决策树
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X_bootstrap, y_bootstrap, feature_indices)
            
            self.trees.append(tree)
            self.feature_indices_list.append(feature_indices)
        
        print("随机森林训练完成!")
    
    def predict(self, X):
        """预测"""
        # 特征缩放
        X_scaled = self.scale_features(X, fit=False)
        
        # 收集所有树的预测结果
        predictions = np.zeros((X.shape[0], self.n_trees))
        
        for i, tree in enumerate(self.trees):
            predictions[:, i] = tree.predict(X_scaled)
        
        # 投票决定最终预测结果
        final_predictions = []
        for i in range(X.shape[0]):
            votes = predictions[i, :]
            final_predictions.append(Counter(votes).most_common(1)[0][0])
        
        return np.array(final_predictions)
    
    def predict_single(self, features):
        """预测单个样本（用于实时识别）"""
        features = np.array(features).reshape(1, -1)
        return self.predict(features)[0]
    
    def save_model(self, filepath):
        """保存模型"""
        model_data = {
            'trees': self.trees,
            'feature_indices_list': self.feature_indices_list,
            'scaler_params': self.scaler_params,
            'n_trees': self.n_trees,
            'max_depth': self.max_depth,
            'n_features': self.n_features
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath):
        """加载模型"""
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.trees = model_data['trees']
        self.feature_indices_list = model_data['feature_indices_list']
        self.scaler_params = model_data['scaler_params']
        self.n_trees = model_data['n_trees']
        self.max_depth = model_data['max_depth']
        self.n_features = model_data['n_features']
        print(f"模型已从 {filepath} 加载")

def load_hand_data(filepath):
    """加载手势数据"""
    print(f"加载手势数据集: {filepath}")
    
    # 读取数据
    df = pd.read_csv(filepath, encoding='utf-8')
    
    # 解析特征列（第3列包含16个特征）
    features_list = []
    labels_list = []
    
    for _, row in df.iterrows():
        try:
            # 解析特征字符串
            feature_str = str(row.iloc[2])  # 第3列
            features = [int(x.strip()) for x in feature_str.split()]
            
            if len(features) == 16:
                features_list.append(features)
                labels_list.append(int(row.iloc[3]))  # 第4列是标签
        except:
            continue
    
    X = np.array(features_list)
    y = np.array(labels_list)
    
    print(f"成功加载 {len(X)} 个样本")
    print(f"特征维度: {X.shape[1]}")
    print(f"类别数量: {len(np.unique(y))}")
    print(f"类别分布: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    return X, y

def train_and_save_model():
    """训练并保存模型"""
    # 加载数据
    X, y = load_hand_data('hand.txt')
    
    # 数据分割
    n_samples = len(X)
    train_ratio = 0.7
    n_train = int(n_samples * train_ratio)
    
    # 随机打乱数据
    indices = np.random.permutation(n_samples)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    
    print(f"\n数据分割: 训练集 {len(X_train)} 样本, 测试集 {len(X_test)} 样本")
    
    # 训练随机森林
    rf = RandomForest(n_trees=100, max_depth=6, n_features=8, random_state=42)
    rf.fit(X_train, y_train)
    
    # 测试模型
    y_pred = rf.predict(X_test)
    accuracy = np.mean(y_pred == y_test)
    print(f"\n测试准确率: {accuracy:.2%}")
    
    # 计算每个类别的准确率
    print("\n各类别准确率:")
    for label in np.unique(y_test):
        mask = y_test == label
        if np.sum(mask) > 0:
            class_acc = np.mean(y_pred[mask] == label)
            print(f"类别 {label}: {class_acc:.2%} ({np.sum(y_pred[mask] == label)}/{np.sum(mask)})")
    
    # 保存模型
    rf.save_model('hand_gesture_model.pkl')
    
    return rf

if __name__ == "__main__":
    # 训练并保存模型
    model = train_and_save_model()