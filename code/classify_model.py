import torch.nn as nn
import numpy as np
import torch

# CNN模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        
        # 卷积层加maxpool
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # 卷积层加maxpool
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # 全连接层分类
        self.fc1 = nn.Linear(64 * (100 // 4), 128)  # 91替换为输入特征的维度数量，X.shape[1]
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 6)  # 输出的维度等于分类数，针对数据集进行调整
    
    def forward(self, x):
        x = self.pool1(torch.relu(self.conv1(x)))
        x = self.pool2(torch.relu(self.conv2(x)))
        
        x = x.view(x.size(0), -1)
        
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        
        return x
    

# 定义LSTM模型
class SimpleLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_classes=3):
        super(SimpleLSTM, self).__init__()
        
        # LSTM 层
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        
        # 全连接层
        self.fc = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        lstm_out, (h_n, c_n) = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :]) # 最后一个时间步的输出
        return out


# Transformer模型
class SimpleTransformer1(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_classes=3, num_heads=8, num_layers=4, max_seq_length=100):
        super(SimpleTransformer, self).__init__()

        self.max_seq_length = max_seq_length
        
        # 位置编码
        self.positional_encoding = nn.Parameter(torch.zeros(1, max_seq_length, hidden_size))

        # Transformer 层
        self.transformer = nn.Transformer(
            d_model=hidden_size,    # 嵌入维度
            nhead=num_heads,        # 自注意力头的数目
            num_encoder_layers=num_layers,  # Transformer 层数
            num_decoder_layers=num_layers,
            dim_feedforward=256,    # 前馈神经网络的维度
            dropout=0.1,
            batch_first=True
        )
        
        # 输入线性层
        self.input_fc = nn.Linear(input_size, hidden_size)

        # 全连接层（用于分类）
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x 的形状是 (batch_size, seq_length, input_size)
        
        # 通过线性层将输入转换为隐藏维度
        x = self.input_fc(x)
        
        # 添加位置编码
        x += self.positional_encoding
        
        # 调整输入形状为 (seq_length, batch_size, hidden_size) 适配 Transformer
        x = x.permute(1, 0, 2)  # 变为 (seq_length, batch_size, hidden_size)
        
        # 使用 Transformer 进行编码
        x = self.transformer(x, x)  # 这里是单向传递，不用解码器
        
        # 使用最后一个时间步的输出进行分类
        x = x[-1, :, :]  # 取最后一个时间步的输出 (batch_size, hidden_size)
        
        # 分类输出
        out = self.fc(x)
        return out

class SimpleTransformer(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_classes=3, num_heads=8, num_layers=4, max_seq_length=100):
        super(SimpleTransformer, self).__init__()

        self.max_seq_length = max_seq_length
        
        # 位置编码
        self.positional_encoding = nn.Parameter(torch.zeros(1, max_seq_length, hidden_size))

        # Transformer 编码器部分
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,    # 嵌入维度
            nhead=num_heads,        # 自注意力头的数目
            dim_feedforward=256,    # 前馈神经网络的维度
            dropout=0.1,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(self.encoder_layer, num_layers=num_layers)

        # 输入线性层
        self.input_fc = nn.Linear(input_size, hidden_size)

        # 全连接层（用于分类）
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x 的形状是 (batch_size, seq_length, input_size)
        
        # 通过线性层将输入转换为隐藏维度
        x = self.input_fc(x)
        
        # 添加位置编码
        x += self.positional_encoding
        
        # 调整输入形状为 (seq_length, batch_size, hidden_size) 适配 Transformer
        x = x.permute(1, 0, 2)  # 变为 (seq_length, batch_size, hidden_size)
        
        # 使用 Transformer 编码器进行编码
        x = self.transformer_encoder(x)  # 只使用编码器
        
        # 使用最后一个时间步的输出进行分类
        x = x[-1, :, :]  # 取最后一个时间步的输出 (batch_size, hidden_size)
        
        # 分类输出
        out = self.fc(x)
        return out
    
# FS-Net模型
class FSNet(nn.Module):
    def __init__(self, num_class):
        super(FSNet, self).__init__()
        vocab_size = 10000
        self.embedding = nn.Embedding(vocab_size, 128)
        self.encoder = nn.GRU(128, 128, num_layers=2, bidirectional=True, batch_first=True)
        self.decoder = nn.GRU(512, 128, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(1024, num_class)
        self.fc_reconstruction = nn.Linear(256, vocab_size)

    def forward(self, x):
        # 输入[batch_size, seq_length]，大于10000的保留10000
        x = torch.clamp(x, max= 10000)
        # 将seq_length个元素的每一个嵌入到128维，形状为[batch_size, seq_length, 128]
        x = self.embedding(x.long())
        # 编码器结构输出为[batch_size, 512]
        encoder_out = self.encoder(x)[1].transpose(0, 1).flatten(1)
        # 扩增一维至[batch_size, 1, 512]
        x = encoder_out.unsqueeze(1)
        # 准备进行解码操作，调整至[batch_size, 100, 512]
        x = x.repeat(1, 100, 1)
        # reconstruction_out[batch_size, 100, 256]  decoder_out[batch_size, 512]
        reconstruction_out, decoder_out = self.decoder(x)
        decoder_out = decoder_out.transpose(0, 1).flatten(1)
        # out是预测结果[batch_size, 6]
        # reconstruction_out是全连接层映射回字典[batch_size, seq_length, vocab_size]
        out = torch.cat([encoder_out, decoder_out], dim=-1)
        out = self.fc(out)

        reconstruction_out = self.fc_reconstruction(reconstruction_out)
        print(reconstruction_out.shape)
        print(out.shape)
        return out, reconstruction_out
    
# SDAE模型
class SDAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, noise_factor=0.1, num_classes=3):
        super(SDAE, self).__init__()

        self.noise_factor = noise_factor
        
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, input_dim),
            nn.Sigmoid()
        )
        
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # 添加噪声,在训练时模拟噪声输入
        noisy_input = x + self.noise_factor * torch.randn_like(x)
        noisy_input = torch.clamp(noisy_input, 0., 1.)  # 保证噪声输入值在合理范围内

        encoded = self.encoder(noisy_input)

        reconstructed = self.decoder(encoded)

        classification_output = self.fc(encoded)
        
        return classification_output, reconstructed

