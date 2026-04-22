import os
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# 自编码器结构
class Autoencoder(nn.Module):
    def __init__(self, y_in=91, y1=256, y2=128, y3=64, y4=32):
        super(Autoencoder, self).__init__()
        self.encoder1 = nn.Sequential(nn.Linear(y_in, y1), nn.ReLU(inplace=True), nn.Dropout(0.2))
        self.encoder2 = nn.Sequential(nn.Linear(y1, y2), nn.ReLU(inplace=True), nn.Dropout(0.2))
        self.encoder3 = nn.Sequential(nn.Linear(y2, y3), nn.ReLU(inplace=True), nn.Dropout(0.2))
        self.encoder4 = nn.Linear(y3, y4)

        self.decoder1 = nn.Sequential(nn.Linear(y4, y3), nn.ReLU(inplace=True))
        self.decoder2 = nn.Sequential(nn.Linear(y3, y2), nn.ReLU(inplace=True))
        self.decoder3 = nn.Sequential(nn.Linear(y2, y1), nn.ReLU(inplace=True))
        self.decoder4 = nn.Sequential(nn.Linear(y1, y_in))

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        d1 = self.decoder1(e4)
        d2 = self.decoder2(d1 + e3)
        d3 = self.decoder3(d2 + e2)
        x = self.decoder4(d3 + e1)
        return x