import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from collections import defaultdict
from sklearn.metrics import f1_score


hyper_params = {#LightGBM
         'boosting_type': 'gbdt',
         'objective': 'multiclass',
         'num_leaves': 4,
         'learning_rate': 0.01,
         'feature_fraction': 0.8,
         'bagging_fraction': 0.7,
         'bagging_freq': 5,
         'verbose': -1,
         'lambda_l1':0.05,
         'lambda_l2':0.15,
         'num_class': 6  # 设置类别数为训练数据中的唯一标签数量
        }

def train_lightgbm(X_train, y_train, X_test, y_test):
        # 使用lgb训练
        lgb_train = lgb.Dataset(data=X_train,label = y_train)
        callbacks = [lgb.early_stopping(stopping_rounds=5)] # 提前结束
        gbm = lgb.train(params=hyper_params,
                        train_set=lgb_train,
                        valid_sets=lgb_train,
                        num_boost_round=50,
                        # early_stopping_rounds=5
                        callbacks=callbacks
                        )
        # 保存模型
        # try:
        #     gbm.save_model("/home/sjs/Dataset-Denoising/model/lightgbm/")
        # except BaseException as exp:
        #     pass
        
        # 测试
        logit = gbm.predict(data=X_test)
        # label_predict = list(map(lambda x : np.argmax(x),logit))
        # 对预测结果进行处理（转换为预测标签）
        label_predict = [np.argmax(x) for x in logit]  # 获取每个样本的预测标签
        
        # 计算每个标签的准确率
        label_accuracy = defaultdict(lambda: {'correct': 0, 'total': 0})
        total = 0
        correct = 0
        
        # 遍历所有的预测结果，按标签分类统计正确和总数
        for true_label, pred_label in zip(y_test, label_predict):
            label_accuracy[true_label]['total'] += 1
            total += 1
            if true_label == pred_label:
                label_accuracy[true_label]['correct'] += 1
                correct += 1
        
        AC = 100 * correct / total
        f1 = f1_score(y_test, label_predict, average='weighted')
        print(f"Accuracy: {AC}%, F1 Score: {f1}")

        

        #   # 输出每个标签的准确率
        # valid_labels = []  # 用来存储有效标签的准确率
        # # 输出每个标签的准确率
        # for label_idx, stats in label_accuracy.items():
        #     # label_name = label_encoder.classes_[label_idx]
        #     accuracy = stats['correct'] / stats['total']
        #     if accuracy > 0.794:  # 只保留准确率大于0的标签
        #         valid_labels.append(accuracy)
        #         # print(f"Label: {label_name}, Accuracy: {accuracy:.4f}")
        
        # print(f'The count of app is {len(valid_labels)}')
        # # 输出准确率
        # print('test accuracy:')
        # # accuracy = accuracy_score(y_test_int,label_predict)
        # # print('[Appscanner Test on {0} accuracy:{1}]'.format(self.dataset,accuracy))
        # # 计算整体准确率（只包含准确率大于0的标签）
        # valid_labels_accuracy = np.mean(valid_labels)
        # print(f'Overall accuracy (excluding 0 accuracy labels): {valid_labels_accuracy:.4f}')

def y_encode(y_array):
    y_dic = {}
    y_set = list(set(y_array))
    y_encoded = np.zeros(len(y_array))
    for i in range(len(y_set)):
        y_dic[y_set[i]] = i
    for i in range(len(y_array)):
        y_encoded[i] = y_dic[y_array[i]]
    return y_encoded


if __name__ == "__main__":
    df = pd.read_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2018-clean/Total_sizes.csv")

    X = df.iloc[:, :100].values
    original_y = df.iloc[:, -1].values
    y = y_encode(original_y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    train_lightgbm(X_train, y_train, X_test, y_test)
