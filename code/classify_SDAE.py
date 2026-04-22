from classify_model import SimpleCNN
from classify_model import SDAE
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from sklearn.metrics import f1_score


device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
print("Use Device:" + str(device))

# 训练模型
def train(model, train_loader, optimizer, classification_loss_fn, reconstruction_loss_fn, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_classification_loss = 0.0
        total_reconstruction_loss = 0.0
        total_samples = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # 清零梯度
            optimizer.zero_grad()

            # 前向传播
            classification_output, reconstructed = model(inputs)

            # 计算分类损失
            classification_loss = classification_loss_fn(classification_output, labels)

            # 计算重构损失
            reconstruction_loss = reconstruction_loss_fn(reconstructed, inputs)

            # 总损失
            loss = classification_loss + reconstruction_loss

            # 反向传播
            loss.backward()
            optimizer.step()

            # 累计损失
            total_loss += loss.item()
            total_classification_loss += classification_loss.item()
            total_reconstruction_loss += reconstruction_loss.item()
            total_samples += labels.size(0)

        avg_loss = total_loss / total_samples
        avg_classification_loss = total_classification_loss / total_samples
        avg_reconstruction_loss = total_reconstruction_loss / total_samples

        print(f"Epoch {epoch+1}/{epochs}, "
              f"Loss: {avg_loss:.4f}, "
              f"Classification Loss: {avg_classification_loss:.4f}, "
              f"Reconstruction Loss: {avg_reconstruction_loss:.4f}")
        
from sklearn.metrics import accuracy_score

def evaluate(model, test_loader):
    model.eval()  # 设置为评估模式
    total_correct = 0
    total_samples = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)

            # 前向传播
            classification_output, _ = model(inputs)

            # 获取预测标签
            _, predicted = torch.max(classification_output, 1)

            total_samples += labels.size(0)
            total_correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    accuracy = 100 * total_correct / total_samples
    f1 = f1_score(all_labels, all_predictions, average='weighted')
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Test F1 Score (weighted): {f1:.4f}")

    return accuracy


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
    df = pd.read_csv("/home/sjs/Dataset-Denoising/dataset-csv/IDS2018-original/Total_sizes.csv")

    X = df.iloc[:, :100].values
    original_y = df.iloc[:, -1].values
    y = y_encode(original_y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # X = X.reshape((X.shape[0], 1, X.shape[1]))

    y = torch.tensor(y, dtype=torch.long)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=40)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    train_data = TensorDataset(X_train, y_train)
    test_data = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    model = SDAE(input_dim=100, hidden_dim=128, num_classes=6).to(device)

    # 定义损失函数和优化器
    classification_loss_fn = nn.CrossEntropyLoss()  # 多分类任务使用交叉熵损失
    reconstruction_loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # 开始训练
    train(model, train_loader, optimizer, classification_loss_fn, reconstruction_loss_fn, epochs=20)

    # 测试模型
    evaluate(model, test_loader)