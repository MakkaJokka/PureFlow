import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score
from collections import defaultdict
import numpy as np

def y_encode(y_array):
    # 对标签进行编码，映射为从0开始的整数
    y_dic = {}
    y_set = list(set(y_array))
    y_encoded = np.zeros(len(y_array))
    for i in range(len(y_set)):
        y_dic[y_set[i]] = i
    for i in range(len(y_array)):
        y_encoded[i] = y_dic[y_array[i]]
    return y_encoded

def train_svm(X_train, y_train, X_test, y_test):
    # 创建并训练SVM分类器
    # svm = SVC(kernel='rbf', random_state=42)
    svm = SVC(kernel='poly', degree=3, coef0=1, random_state=42)
    svm.fit(X_train, y_train)
    
    # 预测
    y_pred = svm.predict(X_test)
    
    # 计算准确率
    AC = accuracy_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred, average='weighted')
    print(f"Accuracy: {AC}%, F1 Score: {f1}")

    # 计算每个标签的准确率
    # label_accuracy = defaultdict(lambda: {'correct': 0, 'total': 0})
    # total = 0
    # correct = 0
    
    # # 遍历所有的预测结果，按标签分类统计正确和总数
    # for true_label, pred_label in zip(y_test, y_pred):
    #     label_accuracy[true_label]['total'] += 1
    #     total += 1
    #     if true_label == pred_label:
    #         label_accuracy[true_label]['correct'] += 1
    #         correct += 1
    
    # # 输出每个标签的准确率
    # for label_idx, stats in label_accuracy.items():
    #     accuracy = stats['correct'] / stats['total']
    #     print(f"Label {label_idx} - Accuracy: {accuracy:.4f}")

if __name__ == "__main__":
    # 读取数据
    df = pd.read_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2018-clean/Total_sizes.csv")

    # 特征和标签
    X = df.iloc[:, :100].values
    original_y = df.iloc[:, -1].values
    y = y_encode(original_y)

    # 数据归一化
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 数据集划分
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 训练SVM模型
    train_svm(X_train, y_train, X_test, y_test)
