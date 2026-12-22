import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math


class TripleAttention(nn.Module):
    """三重注意力机制：空间注意力 + 通道注意力 + 尺度注意力"""

    def __init__(self, in_channels):
        super(TripleAttention, self).__init__()

        # 通道注意力
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 16, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 16, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False),
            nn.Sigmoid()
        )

        # 尺度注意力（多尺度特征融合）
        self.scale_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 4, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 4, in_channels, 1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 通道注意力
        ca = self.channel_attention(x)
        x_ca = x * ca

        # 空间注意力
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_out, max_out], dim=1)
        sa = self.spatial_attention(spatial_input)
        x_sa = x * sa

        # 尺度注意力
        sca = self.scale_attention(x)
        x_sca = x * sca

        # 三重注意力融合
        x_att = x_ca + x_sa + x_sca

        return x_att


class ModifiedResNet50(nn.Module):
    def __init__(self, num_classes=6, dropout_rate=0.5, use_attention=True):
        super(ModifiedResNet50, self).__init__()

        # 加载预训练的ResNet-50
        self.backbone = models.resnet50(pretrained=True)
        self.use_attention = use_attention

        # 在三层之后添加三重注意力机制
        if use_attention:
            self.attention_layer2 = TripleAttention(512)  # layer2输出通道数
            self.attention_layer3 = TripleAttention(1024)  # layer3输出通道数
            self.attention_layer4 = TripleAttention(2048)  # layer4输出通道数

        # 修改分类头
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate * 0.5),
            nn.Linear(512, num_classes)
        )

        # 初始化权重
        self._initialize_weights()

    def _initialize_weights(self):
        """初始化新增层的权重"""
        for m in self.backbone.fc.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # ResNet前向传播
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)

        x = self.backbone.layer2(x)
        if self.use_attention:
            x = self.attention_layer2(x)

        x = self.backbone.layer3(x)
        if self.use_attention:
            x = self.attention_layer3(x)

        x = self.backbone.layer4(x)
        if self.use_attention:
            x = self.attention_layer4(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.backbone.fc(x)

        return x

    def get_feature_maps(self, x):
        """获取中间特征图，用于Grad-CAM可视化"""
        features = []

        # 保存各层输出
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x);
        features.append(x)
        x = self.backbone.layer2(x);
        features.append(x)
        x = self.backbone.layer3(x);
        features.append(x)
        x = self.backbone.layer4(x);
        features.append(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.backbone.fc(x)

        return x, features