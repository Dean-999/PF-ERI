"""Restricted raw-correlation subset adapted from DenseMatching SFNet.

Modified 2026-11-03: this file retains only feature extraction, its two
adaptation layers, and the paired full-correlation forward path.
"""

import torch
from torch import nn
from torch.nn import functional as F


class FeatureExtraction(nn.Module):
    def __init__(self, train_features=False):
        super().__init__()
        from torchvision.models import resnet101

        model = resnet101(weights=None)
        resnet_module_list = [
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4,
        ]
        self.layer1 = nn.Sequential(*resnet_module_list[:5])
        self.layer2 = nn.Sequential(*resnet_module_list[5:6])
        self.layer3 = nn.Sequential(*resnet_module_list[6:7])
        self.layer4 = nn.Sequential(*resnet_module_list[7:8])
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            for param in layer.parameters():
                param.requires_grad = train_features

    def forward(self, image_batch):
        layer1_feat = self.layer1(image_batch)
        layer2_feat = self.layer2(layer1_feat)
        layer3_feat = self.layer3(layer2_feat)
        layer4_feat = self.layer4(layer3_feat)
        return layer1_feat, layer2_feat, layer3_feat, layer4_feat


class adap_layer_feat3(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1024, 1024, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(1024, 1024, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm2d(1024),
            nn.ReLU(),
        )

    def forward(self, feature):
        feature = feature + self.conv1(feature)
        return feature + self.conv2(feature)


class adap_layer_feat4(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(2048, 2048, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(2048),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(2048, 2048, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(2048),
            nn.ReLU(),
        )

    def forward(self, feature):
        feature = feature + self.conv1(feature)
        return feature + self.conv2(feature)


class matching_layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.relu = nn.ReLU()

    @staticmethod
    def L2normalize(x, d=1):
        norm = (x ** 2).sum(dim=d, keepdim=True) + 1e-6
        return x / norm.sqrt()

    def forward(self, feature1, feature2):
        feature1 = self.L2normalize(feature1)
        feature2 = self.L2normalize(feature2)
        batch, channels, h1, w1 = feature1.size()
        h2, w2 = feature2.shape[-2:]
        feature1 = feature1.view(batch, channels, h1 * w1)
        feature2 = feature2.view(batch, channels, h2 * w2)
        corr = torch.bmm(feature2.transpose(1, 2), feature1)
        return self.relu(corr.view(batch, h2 * w2, h1, w1))


def raw_correlations(matching, source_feat3, target_feat3, source_feat4, target_feat4):
    """Return DenseMatching's two full, directionally normalized correlations."""
    corr_feat3 = matching(source_feat3, target_feat3)
    corr_feat4 = matching(source_feat4, target_feat4)
    corr_s2t = corr_feat3 * corr_feat4
    corr_s2t = matching.L2normalize(corr_s2t)

    batch, _, height, width = corr_feat3.size()
    corr_feat3 = corr_feat3.view(batch, height * width, height * width)
    corr_feat3 = corr_feat3.transpose(1, 2).view(batch, height * width, height, width)
    corr_feat4 = corr_feat4.view(batch, height * width, height * width)
    corr_feat4 = corr_feat4.transpose(1, 2).view(batch, height * width, height, width)
    corr_t2s = matching.L2normalize(corr_feat3 * corr_feat4)
    return corr_s2t, corr_t2s


class SFNetRaw(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_extraction = FeatureExtraction(train_features=False)
        self.adap_layer_feat3 = adap_layer_feat3()
        self.adap_layer_feat4 = adap_layer_feat4()
        self.matching_layer = matching_layer()

    def extract_features(self, image_tensor):
        """Return the adapted SFNet feature3 and upsampled feature4 for one image."""
        _, _, feature3, feature4 = self.feature_extraction(image_tensor)
        feature3 = self.adap_layer_feat3(feature3)
        feature4 = F.interpolate(
            self.adap_layer_feat4(feature4), scale_factor=2, mode="bilinear", align_corners=True,
        )
        return feature3, feature4

    def forward(self, im_source, im_target):
        src_feat3, src_feat4 = self.extract_features(im_source)
        tgt_feat3, tgt_feat4 = self.extract_features(im_target)
        corr_s2t, corr_t2s = raw_correlations(
            self.matching_layer, src_feat3, tgt_feat3, src_feat4, tgt_feat4,
        )
        return {
            "correlation_from_s_to_t": corr_s2t,
            "correlation_from_t_to_s": corr_t2s,
            "target_feat": tgt_feat4,
        }
