import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math


class TripleAttention(nn.Module):
    """三重注意力机制：空间注意力 + 通道注意力 + 尺度注意力

    说明（写论文时请按实际实现描述）：
    - 通道注意力：SE 结构，压缩比 16
    - 空间注意力：CBAM 式，通道均值/最大值拼接后 7x7 卷积
    - “尺度注意力”：实现上是第二个 SE 通道注意力（压缩比 4），并没有使用多尺度卷积/池化
    - 三个分支的输出直接相加（没有残差），相当于对原特征做了重新加权和放大
    """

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


def build_resnet50_backbone(pretrained=True):
    """创建 ResNet-50。pretrained=True 时加载 ImageNet 权重（首次会联网下载并缓存）。
    推理/评估时应传 pretrained=False：反正会被训练好的权重覆盖，没必要联网。"""
    if not pretrained:
        try:
            return models.resnet50(weights=None)
        except TypeError:  # torchvision < 0.13
            return models.resnet50(pretrained=False)
    try:
        return models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    except (AttributeError, TypeError):  # torchvision < 0.13
        return models.resnet50(pretrained=True)


# 消融实验用的模型变体（三者训练设置完全相同，只有结构不同）
MODEL_VARIANTS = {
    'baseline':       dict(use_attention=False, head='linear'),  # 原始 ResNet-50，只把 fc 改成 6 类
    'head_only':      dict(use_attention=False, head='mlp'),     # + 新分类头（Dropout/BN/两层全连接）
    'attention_only': dict(use_attention=True,  head='linear'),  # + 三重注意力，原始 fc
    'full':           dict(use_attention=True,  head='mlp'),     # 完整改进模型（论文主模型）
}


class ModifiedResNet50(nn.Module):
    def __init__(self, num_classes=6, dropout_rate=0.5, use_attention=True, head='mlp', pretrained=True):
        super(ModifiedResNet50, self).__init__()

        self.backbone = build_resnet50_backbone(pretrained)
        self.use_attention = use_attention
        self.head = head
        # 记录结构参数，保存 checkpoint 时一起存下来，加载时据此重建同样的结构
        self.arch_config = dict(num_classes=num_classes, dropout_rate=dropout_rate,
                                use_attention=use_attention, head=head)

        # 在三层之后添加三重注意力机制
        if use_attention:
            self.attention_layer2 = TripleAttention(512)  # layer2输出通道数
            self.attention_layer3 = TripleAttention(1024)  # layer3输出通道数
            self.attention_layer4 = TripleAttention(2048)  # layer4输出通道数

        in_features = self.backbone.fc.in_features
        if head == 'linear':
            self.backbone.fc = nn.Linear(in_features, num_classes)
            self._initialize_weights()
            return
        if head != 'mlp':
            raise ValueError(f"未知的分类头类型: {head}")

        # 修改分类头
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

    def gradcam_target_layer(self):
        """Grad-CAM 应挂的层：分类前最后一个特征图（有注意力时取注意力模块输出）。"""
        return self.attention_layer4 if self.use_attention else self.backbone.layer4

    def get_feature_maps(self, x):
        """获取中间特征图（与 forward 完全一致，包含注意力模块），用于可视化"""
        features = []

        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)

        x = self.backbone.layer1(x)
        features.append(x)
        x = self.backbone.layer2(x)
        if self.use_attention:
            x = self.attention_layer2(x)
        features.append(x)
        x = self.backbone.layer3(x)
        if self.use_attention:
            x = self.attention_layer3(x)
        features.append(x)
        x = self.backbone.layer4(x)
        if self.use_attention:
            x = self.attention_layer4(x)
        features.append(x)

        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.backbone.fc(x)

        return x, features