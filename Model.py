import nibabel as nib
import numpy as np
from skimage.transform import resize

def resample_to_spacing(img_nii, target_spacing=(3.0, 3.0, 3.0)):
    """
    将 NIfTI 图像重采样到指定体素间距 (3mm, 3mm, 3mm)。
    img_nii: nibabel Nifti1Image
    返回: resampled_volume (numpy array, float32)
    """
    volume = img_nii.get_fdata().astype(np.float32)
    original_spacing = img_nii.header.get_zooms()[:3]  # (sx, sy, sz)
    zoom = np.array(original_spacing) / np.array(target_spacing)
    # 目标体素数
    new_shape = np.round(np.array(volume.shape) * zoom).astype(int)

    # 使用 scikit-image resize 实现(三线性插值)
    resampled = resize(
        volume,
        new_shape,
        order=1,  # 线性插值
        mode='edge',
        anti_aliasing=False
    ).astype(np.float32)

    return resampled

def zscore_normalize(volume, eps=1e-8):
    """
    对单模态 3D 体数据做 Z-Score 标准化: (x - mean) / std
    """
    mean = volume.mean()
    std = volume.std()
    volume_norm = (volume - mean) / (std + eps)
    return volume_norm

import random
from scipy.ndimage import rotate

def random_flip_3d(volume):
    # 概率 0.5 沿三个维度随机翻转
    if random.random() < 0.5:
        axis = random.choice([0, 1, 2])
        volume = np.flip(volume, axis=axis).copy()
    return volume

def random_rotate_3d(volume, max_angle=10):
    # 在 [-max_angle, max_angle] 范围随机旋转某一个轴平面
    angle = random.uniform(-max_angle, max_angle)
    axis = random.choice([(0, 1), (0, 2), (1, 2)])  # 选择旋转平面
    volume = rotate(volume, angle=angle, axes=axis, reshape=False, order=1, mode='nearest')
    return volume

def random_crop_3d(volume, crop_size=(64, 64, 64)):
    """
    简单随机裁剪，假定 volume 形状 >= crop_size
    """
    z, y, x = volume.shape
    cz, cy, cx = crop_size
    z1 = random.randint(0, max(0, z - cz))
    y1 = random.randint(0, max(0, y - cy))
    x1 = random.randint(0, max(0, x - cx))
    return volume[z1:z1+cz, y1:y1+cy, x1:x1+cx]


import torch
from torch.utils.data import Dataset

class SingleModality3DDataset(Dataset):
    """
    用于 ECV model 或 T2 model：
    - image_paths: list[str], 指向 NIfTI 文件路径
    - labels: list[int] 或 list[float]，二分类/风险标签
    - transform: 可选的 3D 数据增强函数
    """
    def __init__(self, image_paths, labels, transform=None, target_spacing=(3,3,3), crop_size=(64,64,64)):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.target_spacing = target_spacing
        self.crop_size = crop_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]

        nii = nib.load(path)
        vol = resample_to_spacing(nii, target_spacing=self.target_spacing)
        vol = zscore_normalize(vol)

        # 数据增强
        if self.transform:
            vol = self.transform(vol)

        # 若需要裁剪
        vol = random_crop_3d(vol, crop_size=self.crop_size)

        # [D, H, W] -> [1, D, H, W]
        vol = np.expand_dims(vol, axis=0)
        vol_t = torch.from_numpy(vol).float()
        label_t = torch.tensor(label).float()

        return vol_t, label_t
    

from PIL import Image
import torchvision.transforms as T

class Combined2DClinicalDataset(Dataset):
    """
    用于 MobHy-Net:
    - 2D T2-FLAIR + 2D 虚拟 ECV + 临床特征
    """
    def __init__(self, t2_paths, ecv_paths, clinical_features, labels, img_size=224):
        self.t2_paths = t2_paths
        self.ecv_paths = ecv_paths
        self.clinical_features = clinical_features
        self.labels = labels
        self.img_transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(10),
            T.ToTensor(),
            T.Normalize(mean=[0.5]*3, std=[0.5]*3),
        ])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        t2_img = Image.open(self.t2_paths[idx]).convert('RGB')
        ecv_img = Image.open(self.ecv_paths[idx]).convert('RGB')

        t2_tensor = self.img_transform(t2_img)     # [3, H, W]
        ecv_tensor = self.img_transform(ecv_img)   # [3, H, W]

        clin = torch.tensor(self.clinical_features[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)

        return t2_tensor, ecv_tensor, clin, label
    

import torch.nn as nn
import math

class PatchEmbedding3D(nn.Module):
    """
    将 3D 体数据切分为 3D patches，并映射到 D 维嵌入空间。
    输入: (B, C, D, H, W)
    输出: (B, N_patches, embed_dim)
    """
    def __init__(self, in_channels=1, patch_size=(4,4,4), embed_dim=128):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

    def forward(self, x):
        # x: (B, C, D, H, W)
        x = self.proj(x)  # (B, embed_dim, D', H', W')
        x = x.flatten(2)  # (B, embed_dim, N_patches)
        x = x.transpose(1, 2)  # (B, N_patches, embed_dim)
        return x
    

class ViT3D(nn.Module):
    def __init__(
        self,
        in_channels=1,
        patch_size=(4,4,4),
        embed_dim=128,
        depth=6,
        num_heads=4,
        mlp_ratio=4.0,
        num_classes=1,
        use_cls_token=True,
        dropout=0.1
    ):
        super().__init__()
        self.use_cls_token = use_cls_token

        self.patch_embed = PatchEmbedding3D(in_channels, patch_size, embed_dim)

        # 这里先假设输入体裁剪为固定大小，例如 [1, 64, 64, 64]
        # 需要根据 patch_size 推出 N_patches
        dummy = torch.zeros(1, in_channels, 64, 64, 64)
        with torch.no_grad():
            n_patches = self.patch_embed(dummy).shape[1]

        # cls token
        if use_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            n_positions = n_patches + 1
        else:
            self.cls_token = None
            n_positions = n_patches

        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, n_positions, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )

    def forward(self, x):
        # x: (B, C, D, H, W)
        B = x.shape[0]
        x = self.patch_embed(x)  # (B, N, C)

        if self.use_cls_token:
            cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, C)
            x = torch.cat((cls_tokens, x), dim=1)          # (B, 1+N, C)

        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        if self.use_cls_token:
            feat = x[:, 0]       # (B, C)
        else:
            feat = x.mean(dim=1) # mean pooling

        logits = self.head(feat).squeeze(-1)  # (B,) for num_classes=1
        return logits
    

    class MobHyNet(nn.Module):
        def __init__(self, clinical_in_dim, num_classes=1, img_feat_dim=512, 
                    attn_heads=4, dropout=0.1):
            super().__init__()
            # 两个 MobileNetV2 提取器
            self.t2_extractor = MobileNetFeatureExtractor(pretrained=True)
            self.ecv_extractor = MobileNetFeatureExtractor(pretrained=True)

            # 将通道从 2560 -> 512
            self.conv_reduce = nn.Conv2d(
                in_channels=self.t2_extractor.out_channels * 2,
                out_channels=img_feat_dim,
                kernel_size=1
            )
            self.bn_reduce = nn.BatchNorm2d(img_feat_dim)
            self.act = nn.ReLU(inplace=True)

            # 临床特征 -> 100 维
            self.clin_fc = nn.Sequential(
                nn.Linear(clinical_in_dim, 100),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            )

            # 将图像特征展平为 [B, N, C] 形式
            # 注意 N = Hf * Wf, C = img_feat_dim
            self.attn_block = SimpleSelfAttnBlock(embed_dim=img_feat_dim + 100, 
                                                num_heads=attn_heads, 
                                                dropout=dropout)

            self.classifier = nn.Sequential(
                nn.LayerNorm(img_feat_dim + 100),
                nn.Linear(img_feat_dim + 100, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes)
            )

        def forward(self, t2_img, ecv_img, clin_feat):
            # 图像特征
            t2_f = self.t2_extractor(t2_img)    # (B, C, Hf, Wf)
            ecv_f = self.ecv_extractor(ecv_img) # (B, C, Hf, Wf)

            x = torch.cat([t2_f, ecv_f], dim=1) # (B, 2C, Hf, Wf)
            x = self.conv_reduce(x)
            x = self.bn_reduce(x)
            x = self.act(x)                     # (B, img_feat_dim, Hf, Wf)

            B, C, Hf, Wf = x.shape
            x = x.view(B, C, -1).transpose(1, 2)  # (B, N=Hf*Wf, C)

            # 临床特征
            clin = self.clin_fc(clin_feat)        # (B, 100)
            # 扩展到与 N 对齐（简单广播，每个 patch 拼同一临床向量）
            clin_expand = clin.unsqueeze(1).expand(B, x.size(1), 100)  # (B, N, 100)

            x_comb = torch.cat([x, clin_expand], dim=-1)  # (B, N, C+100)

            # 多头自注意力
            x_attn = self.attn_block(x_comb)   # (B, N, C+100)

            # 这里使用 mean pooling 汇聚
            feat = x_attn.mean(dim=1)          # (B, C+100)

            logits = self.classifier(feat).squeeze(-1)  # (B,)
            return logits