import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 1x1 Conv2d instead of Linear, to avoid flattening the tensors
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class EdgeSpatialAttention(nn.Module):
    """Spatial attention guided by Sobel gradients of the feature maps, to highlight intensity jumps."""

    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), 'kernel_size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        # 4 input channels: average, maximum, X gradient and Y gradient
        self.conv1 = nn.Conv2d(4, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

        # Fixed Sobel kernels, not trainable
        sobel_x = torch.tensor([[-1., 0., 1.],
                                [-2., 0., 2.],
                                [-1., 0., 1.]]).view(1, 1, 3, 3)
        sobel_y = torch.tensor([[-1., -2., -1.],
                                [0., 0., 0.],
                                [1., 2., 1.]]).view(1, 1, 3, 3)

        # Buffers follow the model across devices without being updated by the optimizer
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, x):
        # Spatial statistics
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)

        # Edges of the average map; padding=1 keeps the spatial resolution
        grad_x = F.conv2d(avg_out, self.sobel_x, padding=1)
        grad_y = F.conv2d(avg_out, self.sobel_y, padding=1)

        # Absolute values highlight the edges whatever the direction of the gradient
        grad_x = torch.abs(grad_x)
        grad_y = torch.abs(grad_y)

        x_cat = torch.cat([avg_out, max_out, grad_x, grad_y], dim=1)

        # Final convolution compressing the 4 maps into a single attention channel
        out = self.conv1(x_cat)
        return self.sigmoid(out)


class CBAM(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = EdgeSpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


class CBAMBackbone(nn.Module):

    def __init__(
        self,
        backbone="vgg16",
        pretrained=True,
        num_channels=3,
        num_classes=2
    ):

        super().__init__()

        self.backbone = backbone.lower()

        if self.backbone == "vgg16":
            self._build_vgg(
                pretrained,
                num_channels,
                num_classes
            )

        elif self.backbone in self._RESNET_CONSTRUCTORS:
            self._build_resnet(
                pretrained,
                num_channels,
                num_classes
            )

        elif self.backbone == "densenet121":
            self._build_densenet(
                pretrained,
                num_channels,
                num_classes
            )

        elif self.backbone == "efficientnet_b0":
            self._build_efficientnet(
                pretrained,
                num_channels,
                num_classes
            )

        elif self.backbone == "convnext_small":
            self._build_convnext(
                pretrained,
                num_channels,
                num_classes
            )

        else:
            raise ValueError(backbone)

    # backbone -> (torchvision constructor, name of the pretrained weights class)
    # Other resnet variants only need a new row here
    _RESNET_CONSTRUCTORS = {
        "resnet18": (models.resnet18, "ResNet18_Weights"),
        "resnet50": (models.resnet50, "ResNet50_Weights"),
        "resnet152": (models.resnet152, "ResNet152_Weights"),
        # ResNeXt shares the ResNet class of resnet50 (Bottleneck with grouped convolutions)
        "resnext50_32x4d": (models.resnext50_32x4d, "ResNeXt50_32X4D_Weights"),
        "resnext50": (models.resnext50_32x4d, "ResNeXt50_32X4D_Weights"),
    }

    def _build_vgg(self, pretrained, num_channels, num_classes):
        vgg16 = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
        features = list(vgg16.features.children())

        # The 5 main VGG16 blocks, with a CBAM module after each of them, before the pooling
        # Block 1: 64 channels
        self.block1 = nn.Sequential(*features[0:4])
        self.block1[0] = nn.Conv2d(num_channels, 64, kernel_size=3, padding=1)
        self.cbam1 = CBAM(in_planes=64)
        self.pool1 = features[4]

        # Block 2: 128 channels
        self.block2 = nn.Sequential(*features[5:9])
        self.cbam2 = CBAM(in_planes=128)
        self.pool2 = features[9]

        # Block 3: 256 channels
        self.block3 = nn.Sequential(*features[10:16])
        self.cbam3 = CBAM(in_planes=256)
        self.pool3 = features[16]

        # Block 4: 512 channels
        self.block4 = nn.Sequential(*features[17:23])
        self.cbam4 = CBAM(in_planes=512)
        self.pool4 = features[23]

        # Block 5: 512 channels
        self.block5 = nn.Sequential(*features[24:30])
        self.cbam5 = CBAM(in_planes=512)
        self.pool5 = features[30]

        self.avgpool = vgg16.avgpool

        classifier = list(vgg16.classifier.children())

        # num_classes=None: the backbone only returns the features (multimodal model)
        if num_classes is None:
            self.classifier = nn.Sequential(*classifier[:6])
            self.out_features = 4096
        else:
            self.classifier = nn.Sequential(*classifier[:6], nn.Linear(4096, num_classes))

    def _forward_vgg(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)

        x = self.block1(x)
        x = self.cbam1(x)
        x = self.pool1(x)

        x = self.block2(x)
        x = self.cbam2(x)
        x = self.pool2(x)

        x = self.block3(x)
        x = self.cbam3(x)
        x = self.pool3(x)

        x = self.block4(x)
        x = self.cbam4(x)
        x = self.pool4(x)

        x = self.block5(x)
        x = self.cbam5(x)
        x = self.pool5(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x

    def _build_resnet(self, pretrained, num_channels, num_classes):
        constructor, weights_name = self._RESNET_CONSTRUCTORS[self.backbone]
        weights = getattr(models, weights_name).DEFAULT if pretrained else None

        resnet = constructor(weights=weights)

        resnet.conv1 = nn.Conv2d(
            num_channels,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool

        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4

        # The output channels are read from the last normalization of the block:
        # bn2 for BasicBlock (resnet18/34), bn3 for Bottleneck (resnet50/101/152)
        def out_channels(layer):
            last_block = layer[-1]
            bn = getattr(last_block, "bn3", last_block.bn2)
            return bn.num_features

        self.cbam1 = CBAM(out_channels(self.layer1))
        self.cbam2 = CBAM(out_channels(self.layer2))
        self.cbam3 = CBAM(out_channels(self.layer3))
        self.cbam4 = CBAM(out_channels(self.layer4))

        self.avgpool = resnet.avgpool

        if num_classes is None:

            self.fc = nn.Identity()
            self.out_features = resnet.fc.in_features

        else:

            self.fc = nn.Linear(resnet.fc.in_features, num_classes)

    def _forward_resnet(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.cbam1(x)

        x = self.layer2(x)
        x = self.cbam2(x)

        x = self.layer3(x)
        x = self.cbam3(x)

        x = self.layer4(x)
        x = self.cbam4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def _build_densenet(self, pretrained, num_channels, num_classes):
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        densenet = models.densenet121(weights=weights)

        features = densenet.features

        old_conv0 = features.conv0
        features.conv0 = nn.Conv2d(
            num_channels,
            old_conv0.out_channels,
            kernel_size=old_conv0.kernel_size,
            stride=old_conv0.stride,
            padding=old_conv0.padding,
            bias=False
        )

        # Common stem, before the first dense block
        self.stem = nn.Sequential(features.conv0, features.norm0, features.relu0, features.pool0)

        self.dense1 = features.denseblock1
        self.trans1 = features.transition1
        self.dense2 = features.denseblock2
        self.trans2 = features.transition2
        self.dense3 = features.denseblock3
        self.trans3 = features.transition3
        self.dense4 = features.denseblock4
        self.norm5 = features.norm5

        # Each transition receives the output channels of the previous dense block;
        # the last block has no transition, so the channels of norm5 are used
        self.cbam1 = CBAM(self.trans1.conv.in_channels)
        self.cbam2 = CBAM(self.trans2.conv.in_channels)
        self.cbam3 = CBAM(self.trans3.conv.in_channels)
        self.cbam4 = CBAM(self.norm5.num_features)

        if num_classes is None:
            self.classifier = nn.Identity()
            self.out_features = densenet.classifier.in_features
        else:
            self.classifier = nn.Linear(densenet.classifier.in_features, num_classes)

    def _forward_densenet(self, x):
        x = self.stem(x)

        x = self.dense1(x)
        x = self.cbam1(x)
        x = self.trans1(x)

        x = self.dense2(x)
        x = self.cbam2(x)
        x = self.trans2(x)

        x = self.dense3(x)
        x = self.cbam3(x)
        x = self.trans3(x)

        x = self.dense4(x)
        x = self.cbam4(x)
        x = self.norm5(x)

        # Same ending of the torchvision DenseNet
        x = F.relu(x, inplace=True)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x

    def _build_efficientnet(self, pretrained, num_channels, num_classes):
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        efficientnet = models.efficientnet_b0(weights=weights)

        features = efficientnet.features

        # features[0] is the stem Conv2dNormActivation, features[0][0] its Conv2d
        stem_conv = features[0][0]
        features[0][0] = nn.Conv2d(
            num_channels,
            stem_conv.out_channels,
            kernel_size=stem_conv.kernel_size,
            stride=stem_conv.stride,
            padding=stem_conv.padding,
            bias=False
        )

        self.stem = features[0]
        # The 7 MBConv blocks and the final head convolution
        self.stages = nn.ModuleList(list(features[1:]))

        # The output channels of each stage are detected with a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, num_channels, 224, 224)
            h = self.stem(dummy)
            channels = []
            for stage in self.stages:
                h = stage(h)
                channels.append(h.shape[1])

        self.cbams = nn.ModuleList([CBAM(c) for c in channels])

        self.avgpool = efficientnet.avgpool

        out_features = efficientnet.classifier[1].in_features
        if num_classes is None:
            self.classifier = nn.Identity()
            self.out_features = out_features
        else:
            self.classifier = nn.Linear(out_features, num_classes)

    def _forward_efficientnet(self, x):
        x = self.stem(x)

        for stage, cbam in zip(self.stages, self.cbams):
            x = stage(x)
            x = cbam(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x

    def _build_convnext(self, pretrained, num_channels, num_classes):
        weights = models.ConvNeXt_Small_Weights.DEFAULT if pretrained else None
        convnext = models.convnext_small(weights=weights)

        features = convnext.features

        # features[0] is the patchify Conv2dNormActivation, features[0][0] its Conv2d
        stem_conv = features[0][0]
        features[0][0] = nn.Conv2d(
            num_channels,
            stem_conv.out_channels,
            kernel_size=stem_conv.kernel_size,
            stride=stem_conv.stride,
            padding=stem_conv.padding
        )

        self.stem = features[0]

        # ConvNeXt alternates stages (indices 1, 3, 5, 7) and downsampling layers (indices 2, 4, 6)
        self.stage1 = features[1]
        self.down1 = features[2]
        self.stage2 = features[3]
        self.down2 = features[4]
        self.stage3 = features[5]
        self.down3 = features[6]
        self.stage4 = features[7]

        # The output channels of each stage are detected with a dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, num_channels, 224, 224)
            h = self.stem(dummy)
            h = self.stage1(h)
            c1 = h.shape[1]
            h = self.down1(h)
            h = self.stage2(h)
            c2 = h.shape[1]
            h = self.down2(h)
            h = self.stage3(h)
            c3 = h.shape[1]
            h = self.down3(h)
            h = self.stage4(h)
            c4 = h.shape[1]

        self.cbam1 = CBAM(c1)
        self.cbam2 = CBAM(c2)
        self.cbam3 = CBAM(c3)
        self.cbam4 = CBAM(c4)

        self.avgpool = convnext.avgpool

        # convnext.classifier is Sequential(LayerNorm2d, Flatten, Linear)
        self.classifier_norm = convnext.classifier[0]
        lastconv_out = convnext.classifier[2].in_features

        if num_classes is None:
            self.classifier_head = nn.Identity()
            self.out_features = lastconv_out
        else:
            self.classifier_head = nn.Linear(lastconv_out, num_classes)

    def _forward_convnext(self, x):
        x = self.stem(x)

        x = self.stage1(x)
        x = self.cbam1(x)
        x = self.down1(x)

        x = self.stage2(x)
        x = self.cbam2(x)
        x = self.down2(x)

        x = self.stage3(x)
        x = self.cbam3(x)
        x = self.down3(x)

        x = self.stage4(x)
        x = self.cbam4(x)

        x = self.avgpool(x)
        x = self.classifier_norm(x)
        x = torch.flatten(x, 1)
        x = self.classifier_head(x)

        return x

    def forward(self, x):

        if self.backbone == "vgg16":
            return self._forward_vgg(x)

        elif self.backbone in self._RESNET_CONSTRUCTORS:
            return self._forward_resnet(x)

        elif self.backbone == "densenet121":
            return self._forward_densenet(x)

        elif self.backbone == "efficientnet_b0":
            return self._forward_efficientnet(x)

        elif self.backbone == "convnext_small":
            return self._forward_convnext(x)

        raise RuntimeError("Unsupported backbone")
