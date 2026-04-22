import pcap_processor # type: ignore
import time
import pandas as pd
import os
import numpy as np


# 文件夹中所有pcap文件转为CSV文件格式
start_time = time.time()
pcap_dir = "/home/sjs/Dataset-Denoising/dataset-pcap/IDS2017-noisy/"
df_list = []
size_df_list = []

# 遍历文件夹中的所有文件
for filename in os.listdir(pcap_dir):
    if filename.endswith('.pcap'):
        if filename == "DoS_noisy.pcap":
            continue
        file_path = os.path.join(pcap_dir, filename)
        print(f'Processing: {file_path}')
        features, sizes = pcap_processor.genarate_features_vector(file_path, has_ethernet_header=True)
        df_list.append(pd.DataFrame(features))
        df_to_append = pd.DataFrame(sizes).iloc[:, :200]
        print(df_to_append.values.shape[1])
        df_to_append = df_to_append.fillna(0)
        list_num_to_pad = 200 - df_to_append.values.shape[1]
        if list_num_to_pad > 0:
            print(list_num_to_pad)
            zero_data = np.zeros((df_to_append.values.shape[0], list_num_to_pad))
            zero_df = pd.DataFrame(zero_data)
            df_to_append = pd.concat([df_to_append, zero_df], axis=1, ignore_index=True)
        print(df_to_append.values.shape[1])
        size_df_list.append(df_to_append)

df = pd.concat(df_list, ignore_index=True)
size_df = pd.concat(size_df_list, ignore_index=True)
size_df = size_df.fillna(0)

new_columns = {"Label": ["total"] * len(size_df)}
df = pd.concat([df, pd.DataFrame(new_columns)], axis=1)
size_df = pd.concat([size_df, pd.DataFrame(new_columns)], axis=1)

df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-noisy-test/Total.csv", index=False)
size_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-noisy-test/Total_sizes.csv", index=False)
# 记录结束时间
end_time = time.time()
print(f"Processing time: {end_time - start_time:.4f} seconds")



# # 单个pcap文件转为CSV格式
# pcap_path = "/home/sjs/Dataset-Denoising/dataset-pcap/IDS2017-noisy/Infiltration2_noisy.pcap"
# features, sizes = pcap_processor.genarate_features_vector(pcap_path, has_ethernet_header=True)
# feature_df = pd.DataFrame(features).iloc[:30000, :]
# sizes_df = pd.DataFrame(sizes).iloc[:30000, :200]
# new_columns = {"Label": ["Normal"] * len(feature_df)}
# feature_df = pd.concat([feature_df, pd.DataFrame(new_columns)], axis=1)
# feature_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-noisy-test/Infiltration2_noisy.csv", index=False)
# sizes_df = sizes_df.fillna(0)
# print(sizes_df.values.shape[1])
# list_num_to_pad = 200 - sizes_df.values.shape[1]
# if list_num_to_pad > 0:
#     print(list_num_to_pad)
#     zero_data = np.zeros((sizes_df.values.shape[0], list_num_to_pad))
#     zero_df = pd.DataFrame(zero_data)
#     sizes_df = pd.concat([sizes_df, zero_df], axis=1, ignore_index=True)
# sizes_df = pd.concat([sizes_df, pd.DataFrame(new_columns)], axis=1)
# print(sizes_df.values.shape[1])
# sizes_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-noisy-test/Infiltration2_noisy_sizes.csv", index=False)



# 文件夹中所有CSV文件合并为一个，用于构造数据集
# csv_dir = "/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original"
# csv_files = [f for f in os.listdir(csv_dir) if f.endswith('sizes.csv')]

# dfs = []
# sizes_dfs = []

# for csv_file in csv_files:
#     sizes_file_path = os.path.join(csv_dir, csv_file)
#     file_path = sizes_file_path.split('_')[0] + ".csv"
#     df = pd.read_csv(file_path).iloc[:30000, :]
#     dfs.append(df)
#     sizes_df = pd.read_csv(sizes_file_path).iloc[:30000, :]
#     sizes_dfs.append(sizes_df)

# # 将所有 DataFrame 合并为一个大 DataFrame
# combined_df = pd.concat(dfs, ignore_index=True)
# combined_sizes_df = pd.concat(sizes_dfs, ignore_index=True)
# combined_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Total.csv", index=False)
# combined_sizes_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Total_sizes.csv", index=False)



# # 指定CSV文件进行合并
# csv_files = ["/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Mal_Total.csv", "/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Normal.csv"]
# dfs = []
# sizes_dfs = []

# for csv_file in csv_files:
#     sizes_file_path = csv_file
#     df = pd.read_csv(csv_file)
#     dfs.append(df)
#     sizes_file_path = csv_file.split(".")[0] + "_sizes.csv"
#     sizes_df = pd.read_csv(sizes_file_path)
#     sizes_dfs.append(sizes_df)

# combined_df = pd.concat(dfs, ignore_index=True)
# combined_sizes_df = pd.concat(sizes_dfs, ignore_index=True)
# combined_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Total.csv", index=False)
# combined_sizes_df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-original/Total_sizes.csv", index=False)



# df = pd.read_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-clean/Mal_Total_sizes.csv")
# df.columns = list(df.columns[:-1]) + ['Label']
# df.to_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2017-clean/Mal_Total_Label_sizes.csv", index=False)