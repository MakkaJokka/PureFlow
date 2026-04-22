import sklearn.cluster
import pandas as pd
from denoising_model import Autoencoder
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import MeanShift
from sklearn.cluster import estimate_bandwidth
import torch
import random
from torch import nn
import glob
import os
import joblib

min_cluster = 300
TRAIN_EPOCH = 20
TRAIN_BATCH = 16

device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
print("Use Device:" + str(device))

# 去噪模型（使用自编码器）训练
def autoencoder_train(train_data_dic):
    # 最后返回的三个列表，模型列表（每一类对应一个模型）、阈值列表（每个模型的分类阈值）、列别列表（与模型保持对应）
    model_list = []
    thred_list = []
    class_list = []
    
    batch = TRAIN_BATCH
    epoch = TRAIN_EPOCH
    loss_func = nn.MSELoss()
    
    for label, data in train_data_dic.items():
        class_list.append(label)
        data = np.array(data)
        y_in, y1, y2, y3, y4 = data.shape[1], 256, 128, 64, 32
        model = Autoencoder(y_in, y1, y2, y3, y4).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr = 0.005, weight_decay = 5e-4)

        for epoch_cnt in range(epoch):
            print("Epoch:" + str(epoch_cnt))
            shuffle_index = list(range(data.shape[0]))
            random.shuffle(shuffle_index)

            epoch_loss = 0.0

            for batch_cnt in range(int(data.shape[0] / batch)):
                data_input = torch.from_numpy(data[shuffle_index][batch_cnt * batch : (batch_cnt+1) * batch]).float().to(device)
                pred = model(data_input)
                loss = loss_func(pred, data_input)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            
            avg_epoch_loss = epoch_loss / (batch_cnt + 1)  # 计算每个 epoch 的平均损失
            print(f"Epoch {epoch_cnt+1} Loss: {avg_epoch_loss:.4f}")
        mod_eva = model.eval()
        
        # 存储模型
        model_list.append(model)
        
        # 使用data结构中相应标签的数据进行测试，mse_list用于保存重建误差
        mse_list = []
        for batch_cnt in range(int(data.shape[0] / batch)):
            data_input = torch.from_numpy(data[batch_cnt * batch : (batch_cnt+1) * batch]).float().to(device)
            pred = model(data_input)
            for line_cnt in range(pred.shape[0]):
                loss = loss_func(pred[line_cnt], data_input[line_cnt])
                mse_list.append(float(loss.detach().cpu().numpy()))
        # 处理最后一个batch的未满数据
        data_input = torch.from_numpy(data[(batch_cnt + 1) * batch:]).float().to(device)
        pred = model(data_input)
        for line_cnt in range(pred.shape[0]):
            loss = loss_func(pred[line_cnt], data_input[line_cnt])
            mse_list.append(float(loss.detach().cpu().numpy()))

        thred_list.append(np.percentile(np.array(mse_list), 90))
    
    for i in range(len(thred_list)):
        model_filename = f"/home/sjs/Dataset-Denoising/model/denoise_model/model_{i}_{thred_list[i]}.pth"
        torch.save(model_list[i].state_dict(), model_filename)
            
    return model_list, thred_list, class_list

if __name__ == '__main__':

    folder_path = "/home/sjs/Dataset-Denoising/model/denoise_model"  # 模型储存路径
    pth_files = glob.glob(os.path.join(folder_path, "*.pth"))

    if not pth_files:  # 没有存储模型，重新进行训练
        noise_data = pd.read_csv("/home/sjs/Dataset-Denoising/dataset-csv/noise-win/windows.csv").to_numpy()
        scaler = StandardScaler()
        noise_data = scaler.fit_transform(noise_data)
        print(noise_data[:5])
        joblib.dump(scaler, '/home/sjs/Dataset-Denoising/model/DBSCAN_model/model_1.pkl')

        # DBSCAN聚类
        print("Clustering...")
        db_cluster = sklearn.cluster.DBSCAN(eps=0.5, min_samples=8)
        db_cluster.fit(noise_data)

        # 获取聚类结果
        labels = db_cluster.labels_
        unique_labels = set(labels)

        noise_data_dic = {}
        label_to_train = []
        # 输出类的数量和每个类的样本数
        for label in unique_labels:
            if label == -1:
                # print(f"噪声点数量: {np.sum(labels == -1)}")
                continue
            else:
                label_num = np.sum(labels == label)
                # print(f"类 {label} 中的数据点数量: {label_num}")
                if label_num > min_cluster:
                    noise_data_dic[label] = []
                    label_to_train.append(label)

        # 处理用于各模型训练测试的数据，noise_data_dic是一个字典结构，键为label，值为二维array
        print("Train and Teat Data Processing...")
        for i, v in enumerate(labels):
            if v in label_to_train:
                noise_data_dic[v].append(noise_data[i])
        
        noise_train_data_dic = {}
        test_data_total = []
        for label, single_cluster_data in noise_data_dic.items():
            single_cluster_data = np.array(single_cluster_data)
            shuffle_index = list(range(single_cluster_data.shape[0]))
            random.shuffle(shuffle_index)
            single_cluster_data = single_cluster_data[shuffle_index]
            train_percentage = 0.8
            train_num = int(0.8 * len(shuffle_index))
            train_data = single_cluster_data[:train_num, :]
            test_data = single_cluster_data[train_num:, :]
            noise_train_data_dic[label] = train_data
            test_data_total.extend(test_data)

        print("Model Training...")
        model_list, thred_list, class_list = autoencoder_train(noise_train_data_dic)

        # 模型评估
        Loss_list = []
        result_list = []
        loss_func = nn.MSELoss()

        print("Model Evaluating...")
        for i in range(len(test_data_total)):
            # 读取第i条数据并串行输入模型进行测试，重建误差进行保存    
            data_input = torch.from_numpy(np.array(test_data_total[i])).float().to(device)
            mse_test = []
            for model in model_list:
                mod_eva = model.eval()
                pred = model(data_input)
                loss = loss_func(pred, data_input)
                mse_test.append(float(loss.detach().cpu().numpy()))
            
            flag = 0
            for j in range(len(mse_test)):
                if mse_test[j] <= thred_list[j]:
                    result_list.append(1)
                    flag = 1
                    break
            if flag == 0:
                result_list.append(0)
        
        result_array = np.array(result_list)
        print(f"Success: {np.sum(result_array == 1)}")
        print(f"Fail: {np.sum(result_array == 0)}")


    # 原始数据集流级别过滤，同时对流特征和包序列进行过滤
    original_data = pd.read_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Mal_Total.csv").to_numpy()
    original_data_X = original_data[:, :-1]
    # original_data_X = original_data
    original_data_X = original_data_X.astype(np.float32)
    
    # 数据集数据归一化，不改变原有数据，原有数据分类任务前进行归一化
    scaler = StandardScaler()
    scaler = joblib.load('/home/sjs/Dataset-Denoising/model/DBSCAN_model/model_1.pkl')
    original_data_X = scaler.transform(original_data_X)

    original_sizes_data = pd.read_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Mal_Total_sizes.csv").to_numpy()
    index_list = []
    filter_model_list = []
    filter_thred_list = []
    pth_files = glob.glob(os.path.join(folder_path, "*.pth"))
    for pth_file in pth_files:
        model = Autoencoder().to(device)
        model.load_state_dict(torch.load(pth_file, weights_only=True))
        model.eval()
        filter_model_list.append(model)
        filter_thred_list.append(float(pth_file.split('.')[0].split('_')[-1]))

    percent_list = []
    for i in range(original_data.shape[0]):
        print(i)
        data_input = torch.from_numpy(original_data_X[i]).float().to(device)
        mse_test = []
        for model_eva in filter_model_list:
            pred = model_eva(data_input)
            loss_func = nn.MSELoss()
            loss = loss_func(pred, data_input)
            mse_test.append(float(loss.detach().cpu().numpy()))
        
        flag = 0
        for j in range(len(mse_test)):
            if mse_test[j] <= 0.12 * filter_thred_list[j]:
                flag = 1
                percent_list.append(mse_test[j] / filter_thred_list[j])
                print(f"The data is noise!  model: {j}")
                break
        if flag == 0:
            index_list.append(i)
    print(f"AVG Percentage: {sum(percent_list) / len(percent_list)}")
    print(f"Filted: {original_data.shape[0] - len(index_list)}")
    clean_data = original_data[index_list]
    clean_sizes_data = original_sizes_data[index_list]
    data_df = pd.DataFrame(clean_data)
    data_sizes_df = pd.DataFrame(clean_sizes_data)
    data_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-clean/Mal_Total.csv", index=False)
    data_sizes_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-clean/Mal_Total_sizes.csv", index=False)


# Mean Shift算法
# cal_bandwidth = estimate_bandwidth(noise_data, quantile=0.2, n_samples=5000)
# print("估计的带宽：", cal_bandwidth)
# mean_shift = MeanShift(bandwidth=cal_bandwidth)  # 设置带宽（控制窗口大小）
# mean_shift.fit(noise_data)

# # 获取聚类结果
# labels = mean_shift.labels_

# # 获取簇的数量
# unique_labels = np.unique(labels)
# num_clusters = len(unique_labels)

# # 计算每个簇中的数据点数量
# cluster_sizes = [np.sum(labels == label) for label in unique_labels]

# print(f"总共有 {num_clusters} 个簇")
# for i, size in enumerate(cluster_sizes):
#     print(f"簇 {unique_labels[i]} 中的数据点数量: {size}")