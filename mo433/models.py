"""SmallNet student family, projectors and the frozen DINO ViT-S/16 teacher."""
import torch
import torch.nn as nn
import torch.nn.functional as F

SIZES = {"S": 16, "L": 32}          # base width w; the only scaling rule
SEEDS = {"S": [0, 1, 2], "L": [0, 1]}
TEACHER_NAME = "vit_small_patch16_224.dino"
TEACHER_RES = 224
TEACHER_DIM = 384


class BasicBlock(nn.Module):
    """Two 3x3 convolutions with BN; 1x1 conv + BN on the skip when the shape changes."""

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = nn.Identity()
        if stride != 1 or cin != cout:
            self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.skip(x), inplace=True)


class SmallNet(nn.Module):
    """ResNet-18 layout with a small-image stem and reduced width.

    stem: 3x3 conv stride 2 (96 -> 48 px), BN, ReLU (no 7x7 conv, no max-pool)
    4 stages x 2 basic blocks, widths w, 2w, 4w, 8w at 48, 24, 12, 6 px
    global average pooling -> 8w-dimensional feature, no classification head.
    """

    def __init__(self, w=16):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, w, 3, 2, 1, bias=False), nn.BatchNorm2d(w), nn.ReLU(inplace=True))
        widths, strides = [w, 2 * w, 4 * w, 8 * w], [1, 2, 2, 2]
        layers, cin = [], w
        for cout, s in zip(widths, strides):
            layers += [BasicBlock(cin, cout, s), BasicBlock(cout, cout, 1)]
            cin = cout
        self.stages = nn.Sequential(*layers)
        self.num_features = 8 * w
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return torch.flatten(F.adaptive_avg_pool2d(self.stages(self.stem(x)), 1), 1)


def build_student(size, seed):
    """Same seed -> same initial weights in rows A, B and C."""
    torch.manual_seed(seed)
    return SmallNet(SIZES[size])


def vicreg_projector(d, hidden=1024):
    """Row B head: (Linear-BN-ReLU) x 2 -> Linear, 1024-d. Discarded after training."""
    return nn.Sequential(
        nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
        nn.Linear(hidden, hidden))


def distill_projector(d, out=TEACHER_DIM, hidden=2048):
    """Row C head: Linear-BN-GELU-Linear -> teacher dimension. Discarded after training."""
    return nn.Sequential(nn.Linear(d, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Linear(hidden, out))


class Teacher(nn.Module):
    """Frozen DINO ViT-S/16 (timm). Input: the student's 96-px normalized view, upsampled
    bicubically to 224 px. Output: class token after the final norm (384-d), in fp32."""

    def __init__(self):
        super().__init__()
        import timm
        self.vit = timm.create_model(TEACHER_NAME, pretrained=True, num_classes=0)
        self.vit.eval()
        for p in self.vit.parameters():
            p.requires_grad = False

    def train(self, mode=True):          # the teacher never leaves eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        x = F.interpolate(x, size=(TEACHER_RES, TEACHER_RES), mode="bicubic", align_corners=False)
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.is_cuda):
            return self.vit(x).float()


def count_params(m):
    return sum(p.numel() for p in m.parameters())
