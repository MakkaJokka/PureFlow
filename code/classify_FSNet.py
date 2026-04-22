from classify_model import FSNet
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, TensorDataset
from torch import nn
from torch import optim
from sklearn.metrics import f1_score
import torch.nn.functional as F


device = torch.device('cuda:2' if torch.cuda.is_available() else 'cpu')
print("Use Device:" + str(device))

def train_model(model, train_loader, optimizer, classification_loss_fn, reconstruction_loss_fn, epochs=10):
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        total_classification_loss = 0.0
        total_reconstruction_loss = 0.0
        total_samples = 0

        for batch_idx, (inputs, labels) in enumerate(train_loader):
            inputs, labels = inputs.to(device), labels.to(device)

            # inputs_for_cal = 
            
            optimizer.zero_grad()
            outputs, reconstruction_out = model(inputs)
            
            classification_loss = classification_loss_fn(outputs, labels)
            
            reconstruction_loss = reconstruction_loss_fn(reconstruction_out.view(-1, 10000), torch.clamp(inputs, max=10000).long().view(-1))

            loss = classification_loss + reconstruction_loss

            loss.backward()
            optimizer.step()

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

def evaluate_model(model, test_loader):
    model.eval()
    total_correct = 0
    total_samples = 0
    all_labels = []
    all_predictions = []
    
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs, _ = model(inputs)
            _, predicted = torch.max(outputs, 1)

            total_samples += labels.size(0)
            total_correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())

    accuracy = 100 * total_correct / total_samples
    print(f"Test Accuracy: {accuracy:.2f}%")
    

    f1 = f1_score(all_labels, all_predictions, average='weighted')
    print(f"F1 Score: {f1:.4f}")

    return accuracy, f1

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
    original_y = df.iloc[:, -1].values
    y = y_encode(original_y)

    # scaler = StandardScaler()
    # X = scaler.fit_transform(X)

    max_seq_length = 100  # 设定一个最大序列长度，和rosetta保持一致

    X_padded = X[:, :max_seq_length]
    X_padded = X_padded.reshape(X_padded.shape[0], X_padded.shape[1])
    X_padded = np.abs(X_padded)

    y = torch.tensor(y, dtype=torch.long)

    X_train, X_test, y_train, y_test = train_test_split(X_padded, y, test_size=0.2, random_state=40)

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    train_data = TensorDataset(X_train, y_train)
    test_data = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_data, batch_size=16, shuffle=False)

    model = FSNet(num_class=6).to(device)

    classification_loss_fn = nn.CrossEntropyLoss()
    reconstruction_loss_fn = nn.MSELoss()

    optimizer = optim.Adam(model.parameters(), lr=0.001)

    torch.cuda.empty_cache()

    train_model(model, train_loader, optimizer, classification_loss_fn, reconstruction_loss_fn, epochs=10)

    evaluate_model(model, test_loader)
