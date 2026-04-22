from classify_model import SimpleLSTM
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch import nn
from torch import optim
from sklearn.metrics import f1_score


device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
print("Use Device:" + str(device))

# 训练模型
def train_model(model, train_loader, criterion, optimizer, num_epochs=10):
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
        
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss / len(train_loader):.4f}")


# 评估模型
def evaluate_model(model, test_loader):
    model.eval()
    correct = 0
    total = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total
    f1 = f1_score(all_labels, all_preds, average='weighted')
    print(f"Test Accuracy: {accuracy:.2f}%")
    print(f"Test F1 Score (weighted): {f1:.4f}")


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

    X = df.iloc[:, :-1].values
    original_y = df.iloc[:, -1].values   # 包序列方案的标签值可能需要单独维护一个列表
    y = y_encode(original_y)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    max_seq_length = 100  # 设定一个最大序列长度，和rosetta保持一致
    
    # 填充或截断
    X_padded = X[:, :max_seq_length]
    X_padded = X_padded.reshape(X_padded.shape[0], X_padded.shape[1], 1)

    y = torch.tensor(y, dtype=torch.long)

    X_train, X_test, y_train, y_test = train_test_split(X_padded, y, test_size=0.2, random_state=40)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    train_data = TensorDataset(X_train, y_train)
    test_data = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    # 初始化模型
    model = SimpleLSTM(input_size=1, hidden_size=64, num_classes=len(np.unique(y))).to(device)  # num_classes 是类别的数量

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.0005)

    train_model(model, train_loader, criterion, optimizer, num_epochs=50)
    
    evaluate_model(model, test_loader)