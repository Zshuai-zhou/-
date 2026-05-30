
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WRT-SAM for 光电芯片异常检测（仅缺陷图训练版）

相对原版 wrt_sam_chip.py 的主要修改：
1. 修正 decoder 融合逻辑，避免在 Mask Decoder 中重复叠加 image_embeddings
2. 增加论文消融模式：baseline / fpg / mspg / full
3. FPG 改为更接近论文的 patch-wise top1 DCT -> FC -> Conv2d
4. 保留 IoU / Recall / Precision 评估，并新增论文口径 PR-AUC（P-R 曲线下面积）
5. 增加更接近论文的预处理模式：先保持高度、宽度裁切/填充到 640，再送入 SAM 输入尺寸
6. 保留你原有 Adapter-SAM image_encoder 的调用方式
7. 适配“训练集全部为缺陷图”的场景，去掉正常图特殊处理
8. 新增断点续训功能：支持从 checkpoint_epoch*.pth / best_model.pth 继续训练
"""

import os
import json
import random
import glob
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from sklearn.metrics import average_precision_score


# ============================================================================
# 0. 工具函数
# ============================================================================

def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)



def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    """
    在输出目录中自动寻找最新的 checkpoint_epoch*.pth。
    若不存在 epoch checkpoint，则回退到 best_model.pth。
    """
    pattern = os.path.join(output_dir, "checkpoint_epoch*.pth")
    candidates = glob.glob(pattern)

    def _epoch_num(path: str) -> int:
        name = os.path.basename(path)
        digits = "".join(ch for ch in name if ch.isdigit())
        return int(digits) if digits else -1

    if len(candidates) > 0:
        candidates = sorted(candidates, key=_epoch_num)
        return candidates[-1]

    best_path = os.path.join(output_dir, "best_model.pth")
    if os.path.exists(best_path):
        return best_path
    return None


def load_json_log(log_path: str) -> List[Dict[str, float]]:
    """安全读取已有 train_log.json，续训时用于追加日志。"""
    if not os.path.exists(log_path):
        return []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
    except Exception as e:
        print(f"[WARN] Failed to load existing train log: {e}")
    return []


def save_training_checkpoint(
    path: str,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    metrics: Dict[str, float],
    args,
    best_iou: float,
) -> None:
    """统一保存 checkpoint，包含模型、优化器、调度器、指标和参数。"""
    ckpt = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
        "args": vars(args),
        "best_iou": float(best_iou),
    }
    if scheduler is not None:
        ckpt["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(ckpt, path)


def find_mask_path(mask_dir: str, image_name: str) -> Optional[str]:
    """
    根据图像文件名自动匹配 mask 文件，兼容不同扩展名。
    """
    stem = os.path.splitext(image_name)[0]
    candidates = [
        f"{stem}.png",
        f"{stem}.jpg",
        f"{stem}.jpeg",
        f"{stem}.bmp",
        f"{stem}_mask.png",
        f"{stem}_gt.png",
    ]
    for name in candidates:
        path = os.path.join(mask_dir, name)
        if os.path.exists(path):
            return path
    return None


def center_crop_or_pad_width(image: np.ndarray, target_width: int, pad_value: int = 0) -> np.ndarray:
    """
    保持高度不变，仅对宽度做中心裁剪或填充到 target_width。
    """
    h, w = image.shape[:2]
    if w == target_width:
        return image

    if w > target_width:
        start = (w - target_width) // 2
        end = start + target_width
        return image[:, start:end]

    pad_left = (target_width - w) // 2
    pad_right = target_width - w - pad_left
    if image.ndim == 2:
        return cv2.copyMakeBorder(image, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=pad_value)
    return cv2.copyMakeBorder(image, 0, 0, pad_left, pad_right, cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value))




def resize_longest_side_and_pad(
    image: np.ndarray,
    target_size: int = 1024,
    pad_value: int = 0,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    不裁剪原图内容：按长边等比例缩放到 target_size，再将短边居中补边到 target_size。

    用途：
    - 保留完整芯片图像与边缘缺陷；
    - 避免 square 模式的强制拉伸变形；
    - 避免 paper640 模式的宽度中心裁剪。
    """
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"Invalid image size: {(h, w)}")

    scale = float(target_size) / float(max(h, w))
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left

    if image.ndim == 2:
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=pad_value,
        )
    else:
        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(pad_value, pad_value, pad_value),
        )

    return padded


def preprocess_image_and_mask(
    image: np.ndarray,
    mask: Optional[np.ndarray],
    preprocess_mode: str = "paper640",
    crop_width: int = 640,
    sam_input_size: int = 1024,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    preprocess_mode:
    - square: 直接拉伸到 sam_input_size x sam_input_size，不裁剪但会改变长宽比例；
    - paper640: 先保持高度，仅把宽度中心裁剪/填充到 crop_width，再 resize；
    - pad_square: 不裁剪，保持原图长宽比例，长边缩放到 sam_input_size，短边补边。
    """
    if preprocess_mode not in {"square", "paper640", "pad_square"}:
        raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")

    if preprocess_mode == "paper640":
        image = center_crop_or_pad_width(image, crop_width, pad_value=0)
        if mask is not None:
            mask = center_crop_or_pad_width(mask, crop_width, pad_value=0)

        image = cv2.resize(image, (sam_input_size, sam_input_size), interpolation=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, (sam_input_size, sam_input_size), interpolation=cv2.INTER_NEAREST)
        return image, mask

    if preprocess_mode == "square":
        image = cv2.resize(image, (sam_input_size, sam_input_size), interpolation=cv2.INTER_LINEAR)
        if mask is not None:
            mask = cv2.resize(mask, (sam_input_size, sam_input_size), interpolation=cv2.INTER_NEAREST)
        return image, mask

    # pad_square：不裁剪，不强制拉伸变形；图像用双线性插值，mask 用最近邻插值。
    image = resize_longest_side_and_pad(
        image,
        target_size=sam_input_size,
        pad_value=0,
        interpolation=cv2.INTER_LINEAR,
    )
    if mask is not None:
        mask = resize_longest_side_and_pad(
            mask,
            target_size=sam_input_size,
            pad_value=0,
            interpolation=cv2.INTER_NEAREST,
        )
    return image, mask

def binary_iou_from_logits(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    pred = torch.sigmoid(logits)
    pred = pred.view(pred.size(0), -1)
    target = target.view(target.size(0), -1)

    inter = (pred * target).sum(dim=1)
    union = pred.sum(dim=1) + target.sum(dim=1) - inter
    iou = (inter + smooth) / (union + smooth)
    return iou


# ============================================================================
# 1. 频率提示生成器 (Frequency Prompt Generator)
# 更接近论文：patch-wise top1 DCT -> FC -> Conv2d
# ============================================================================

class FrequencyPromptGenerator(nn.Module):
    """
    频率提示生成器（更接近论文版）

    论文主线：
    X -> MSCDCT(top1) -> FC -> Conv2d -> Pf

    这里做法：
    1. 将输入图像按 target_size 划分为 patch grid
    2. 对每个 patch 计算 top1 DCT 系数 (u=0, v=0)
    3. 对每个 patch 的通道向量做 FC 映射
    4. reshape 成空间特征图，再用 Conv2d 生成频率提示
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 256, hidden_dim: int = 512):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_channels),
            nn.Sigmoid(),   # 论文右侧 FC Layer 图示：Linear→ReLU→Linear→Sigmoid
        )
        self.conv_embed = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    @staticmethod
    def _top1_patch_dct(patches: torch.Tensor) -> torch.Tensor:
        """
        patches: [B, C, Gh, Gw, Ph, Pw]
        返回:    [B, C, Gh, Gw]

        标准 DCT-II 的 u=0 分量：
          F(0, 0) = (1/Ph)(1/Pw) * sum_{i,j} x[i,j] * cos(pi*(2i+1)*0/(2*Ph)) * cos(...)
                 = (1/Ph)(1/Pw) * sum x[i,j]   （因为 cos(0)=1）
        即 patch 均值（乘以归一化常数，这里省略常数因子，由后续 FC 学习吸收）。
        """
        b, c, gh, gw, ph, pw = patches.shape
        # u=v=0 时 DCT-II basis = cos(pi*(2i+1)*0/(2P)) = 1，DC 系数即 patch 均值
        coeff = patches.mean(dim=(-1, -2))   # [B, C, Gh, Gw]
        return coeff

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
        """
        x: [B, 3, H, W]
        return: [B, 256, Gh, Gw]
        """
        b, c, h, w = x.shape
        gh, gw = target_size
        if h % gh != 0 or w % gw != 0:
            raise ValueError(
                f"Input size {(h, w)} is not divisible by target_size {(gh, gw)}. "
                f"Please keep SAM input compatible."
            )

        ph = h // gh
        pw = w // gw

        # [B, C, Gh, Ph, Gw, Pw] -> [B, C, Gh, Gw, Ph, Pw]
        patches = x.view(b, c, gh, ph, gw, pw).permute(0, 1, 2, 4, 3, 5).contiguous()
        dct_coeff = self._top1_patch_dct(patches)  # [B, C, Gh, Gw]

        # 对每个 patch 的通道向量做 FC
        patch_vec = dct_coeff.permute(0, 2, 3, 1).contiguous()   # [B, Gh, Gw, C]
        patch_vec = patch_vec.view(b * gh * gw, c)               # [B*Gh*Gw, C]
        patch_embed = self.fc(patch_vec)                         # [B*Gh*Gw, out_channels]
        patch_embed = patch_embed.view(b, gh, gw, self.out_channels).permute(0, 3, 1, 2).contiguous()

        prompt = self.conv_embed(patch_embed)
        return prompt


# ============================================================================
# 2. 多尺度提示生成器 (Multi-scale Prompt Generator)
# ============================================================================

class MultiScalePromptGenerator(nn.Module):
    """
    多尺度提示生成器 - 与论文主线一致：
    Dconv -> 多分支 strip depthwise conv (7/11/21) -> Conv1x1 -> 与输入逐元素乘
    """

    def __init__(self, in_channels: int = 256, out_channels: int = 256):
        super().__init__()

        self.dw_conv = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=5, padding=2, groups=in_channels, bias=False
        )

        self.scale0 = nn.Identity()

        self.scale1_conv1 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(1, 7), padding=(0, 3), groups=in_channels, bias=False
        )
        self.scale1_conv2 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(7, 1), padding=(3, 0), groups=in_channels, bias=False
        )

        self.scale2_conv1 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(1, 11), padding=(0, 5), groups=in_channels, bias=False
        )
        self.scale2_conv2 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(11, 1), padding=(5, 0), groups=in_channels, bias=False
        )

        self.scale3_conv1 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(1, 21), padding=(0, 10), groups=in_channels, bias=False
        )
        self.scale3_conv2 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=(21, 1), padding=(10, 0), groups=in_channels, bias=False
        )

        self.fusion_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_dw = self.dw_conv(x)

        scale0 = self.scale0(x_dw)
        scale1 = self.scale1_conv2(self.scale1_conv1(x_dw))
        scale2 = self.scale2_conv2(self.scale2_conv1(x_dw))
        scale3 = self.scale3_conv2(self.scale3_conv1(x_dw))

        multi_scale = scale0 + scale1 + scale2 + scale3
        attended = multi_scale * x
        prompt = self.fusion_conv(attended)
        return prompt


# ============================================================================
# 3. WRT-SAM 主模型
# 增加 mode: baseline / fpg / mspg / full
# 修正 decoder 融合逻辑
# ============================================================================

class WRTSAM(nn.Module):
    """
    mode:
    - baseline: 仅 SAM-Adapter baseline
    - fpg: baseline + FPG
    - mspg: baseline + MSPG
    - full: baseline + FPG + MSPG
    """

    def __init__(
        self,
        sam_checkpoint: str,
        model_type: str = "vit_b",
        device: str = "cuda",
        mode: str = "full",
        freeze_mask_decoder: bool = True,
        freeze_prompt_encoder: bool = True,
    ):
        super().__init__()

        self.device = device
        self.model_type = model_type
        self.mode = mode

        print(f"[INFO] Loading SAM model: {model_type}")
        try:
            from segment_anything import sam_model_registry
            sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
        except Exception as e:
            print(f"[ERROR] Failed to load SAM: {e}")
            print("Please ensure your local segment_anything package can load the adapted image_encoder.")
            raise

        sam.to(device)

        self.image_encoder = sam.image_encoder
        self.mask_decoder = sam.mask_decoder
        self.prompt_encoder = sam.prompt_encoder

        if model_type == "vit_b":
            self.prompt_embed_dim = 256
            self.feature_size = (64, 64)
        elif model_type == "vit_l":
            self.prompt_embed_dim = 256
            self.feature_size = (64, 64)
        elif model_type == "vit_h":
            self.prompt_embed_dim = 256
            self.feature_size = (64, 64)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        print("[INFO] Freezing SAM backbone except adapters...")
        for name, param in self.image_encoder.named_parameters():
            if "adapter" in name.lower():
                param.requires_grad = True
                print(f"  ✓ Trainable adapter: {name}")
            else:
                param.requires_grad = False

        if freeze_mask_decoder:
            for param in self.mask_decoder.parameters():
                param.requires_grad = False

        if freeze_prompt_encoder:
            for param in self.prompt_encoder.parameters():
                param.requires_grad = False

        self.fpg = None
        self.mspg = None

        if mode in {"fpg", "full"}:
            self.fpg = FrequencyPromptGenerator(
                in_channels=3,
                out_channels=self.prompt_embed_dim,
            ).to(device)
            print("  ✓ Frequency Prompt Generator enabled")

        if mode in {"mspg", "full"}:
            self.mspg = MultiScalePromptGenerator(
                in_channels=self.prompt_embed_dim,
                out_channels=self.prompt_embed_dim,
            ).to(device)
            print("  ✓ Multi-scale Prompt Generator enabled")

        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[INFO] Total parameters: {total_params:,}")
        print(f"[INFO] Trainable parameters: {trainable_params:,} ({100.0 * trainable_params / total_params:.2f}%)")

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        b = image.shape[0]

        # 1. 图像编码器提取图像嵌入
        image_embeddings = self.image_encoder(image)  # [B, 256, 64, 64]

        # 2. 使用 SAM 原始 no-mask embedding 作为基础 dense prompt
        #    不能直接用全 0，否则 baseline 模式下等于完全没有 prompt
        if hasattr(self.prompt_encoder, "no_mask_embed"):
            dense_prompt_embeddings = self.prompt_encoder.no_mask_embed.weight.reshape(
                1, -1, 1, 1
            ).expand(
                b,
                -1,
                self.feature_size[0],
                self.feature_size[1]
            ).to(image.device)
        else:
            dense_prompt_embeddings = torch.zeros_like(image_embeddings)

        # 3. 如果启用 FPG，则加入频率提示
        if self.fpg is not None:
            freq_prompt = self.fpg(image, target_size=self.feature_size)
            dense_prompt_embeddings = dense_prompt_embeddings + freq_prompt

        # 4. 如果启用 MSPG，则加入多尺度提示
        if self.mspg is not None:
            ms_prompt = self.mspg(image_embeddings)
            dense_prompt_embeddings = dense_prompt_embeddings + ms_prompt

        # 5. 当前任务不使用点提示/框提示，所以 sparse prompt 为空
        sparse_embeddings = torch.zeros(
            (b, 0, self.prompt_embed_dim),
            device=image.device
        )

        # 6. Mask Decoder 输出低分辨率 mask
        low_res_masks, _ = self.mask_decoder(
            image_embeddings=image_embeddings,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_prompt_embeddings,
            multimask_output=False
        )

        # 7. 上采样回原输入尺寸
        masks = F.interpolate(
            low_res_masks,
            size=(image.shape[-2], image.shape[-1]),
            mode="bilinear",
            align_corners=False
        )

        return masks


# ============================================================================
# 4. 数据集
# ============================================================================

class ChipDefectDataset(Dataset):
    """
    光电芯片缺陷数据集

    mask 读入后统一二值化到 0/1。
    保存文件可以是 0/255，也可以是 0/1。
    """

    def __init__(
        self,
        image_dir: str,
        mask_dir: Optional[str] = None,
        sam_input_size: int = 1024,
        preprocess_mode: str = "paper640",
        crop_width: int = 640,
        force_gray_to_rgb: bool = False,
        mask_dilate_iter: int = 0,
    ):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.sam_input_size = sam_input_size
        self.preprocess_mode = preprocess_mode
        self.crop_width = crop_width
        self.force_gray_to_rgb = force_gray_to_rgb
        self.mask_dilate_iter = mask_dilate_iter

        self.image_files = sorted([
            f for f in os.listdir(image_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"))
        ])
        if len(self.image_files) == 0:
            raise ValueError(f"No images found in {image_dir}")

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        ])

        print(f"[Dataset] Loaded {len(self.image_files)} images from {image_dir}")
        if mask_dir is not None:
            print(f"[Dataset] Masks from {mask_dir}")
        print(f"[Dataset] preprocess_mode={preprocess_mode}, crop_width={crop_width}, sam_input_size={sam_input_size}")
        print(f"[Dataset] mask_dilate_iter={mask_dilate_iter}")

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)

        image_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise ValueError(f"Cannot load image: {img_path}")

        if self.force_gray_to_rgb:
            gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
            image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        else:
            image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        original_size = image.shape[:2]

        mask = None
        if self.mask_dir is not None:
            mask_path = find_mask_path(self.mask_dir, img_name)
            if mask_path is not None:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"Cannot load mask: {mask_path}")
            else:
                raise FileNotFoundError(f"Cannot find mask for image: {img_name}")

        image, mask = preprocess_image_and_mask(
            image=image,
            mask=mask,
            preprocess_mode=self.preprocess_mode,
            crop_width=self.crop_width,
            sam_input_size=self.sam_input_size,
        )

        if mask is None:
            mask = np.zeros((self.sam_input_size, self.sam_input_size), dtype=np.uint8)

        # 统一到 0/1。你的缺陷 GT 很细，前几轮训练可适当膨胀，增强小目标梯度。
        mask = (mask > 0).astype(np.uint8)
        if self.mask_dilate_iter > 0 and mask.sum() > 0:
            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=self.mask_dilate_iter)
        mask = mask.astype(np.float32)

        image_pil = Image.fromarray(image)
        image_tensor = self.transform(image_pil)
        mask_tensor = torch.from_numpy(mask).float().unsqueeze(0)

        sample = {
            "image": image_tensor,
            "mask": mask_tensor,
            "filename": img_name,
            "orig_h": torch.tensor(original_size[0]),
            "orig_w": torch.tensor(original_size[1]),
        }
        return sample


# ============================================================================
# 5. 损失函数
# ============================================================================

def hybrid_defect_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1e-6,
    bce_w: float = 1.0,
    dice_w: float = 1.0,
    iou_w: float = 1.0,
    max_pos_weight: float = 50.0,
) -> torch.Tensor:
    """
    小缺陷分割推荐损失：加权 BCE + Dice Loss + IoU Loss。

    为什么不用单独 IoU Loss：
    - 你的 GT 缺陷区域非常细，前景像素占比常常小于 0.5%。
    - 单独 IoU Loss 在训练早期梯度弱，loss 很容易卡在 0.9 左右。
    - BCE 提供逐像素监督，Dice/IoU 约束整体重叠，更适合细小缺陷。
    """
    target = target.float()
    probs = torch.sigmoid(logits)

    # 动态前景权重：避免极少数缺陷像素被背景淹没。
    # 用 batch 级别权重，避免每张图波动过大。
    pos = target.sum()
    neg = target.numel() - pos
    pos_weight = (neg / (pos + smooth)).detach().clamp(min=1.0, max=max_pos_weight)

    bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=pos_weight
    )

    probs_flat = probs.view(probs.size(0), -1)
    target_flat = target.view(target.size(0), -1)

    inter = (probs_flat * target_flat).sum(dim=1)
    pred_sum = probs_flat.sum(dim=1)
    gt_sum = target_flat.sum(dim=1)

    dice = (2.0 * inter + smooth) / (pred_sum + gt_sum + smooth)
    dice_loss = 1.0 - dice.mean()

    union = pred_sum + gt_sum - inter
    iou = (inter + smooth) / (union + smooth)
    iou_loss = 1.0 - iou.mean()

    loss = bce_w * bce + dice_w * dice_loss + iou_w * iou_loss
    return loss


def iou_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """保留原 IoU Loss，便于消融对比。"""
    pred = torch.sigmoid(pred)
    pred_flat = pred.view(pred.size(0), -1)
    target_flat = target.view(target.size(0), -1)
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1) - intersection
    iou = (intersection + smooth) / (union + smooth)
    return (1.0 - iou).mean()


# ============================================================================
# 6A. 基于缺陷数量的目标级评估工具
# ============================================================================

def _connected_components_binary(mask_np: np.ndarray, min_area: int = 1):
    """
    对二值缺陷 mask 做连通域分析。
    返回：
    - labels: 连通域标签图，背景为 0，缺陷实例从 1 开始
    - num: 缺陷实例数量
    - areas: 每个缺陷实例面积列表
    """
    mask_np = (mask_np > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_np, connectivity=8)

    if min_area <= 1:
        return labels, num_labels - 1, stats[1:, cv2.CC_STAT_AREA].tolist()

    # 过滤过小连通域，避免孤立噪点被计为一个缺陷
    filtered = np.zeros_like(mask_np, dtype=np.uint8)
    for lab in range(1, num_labels):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area >= min_area:
            filtered[labels == lab] = 1

    num_labels2, labels2, stats2, _ = cv2.connectedComponentsWithStats(filtered, connectivity=8)
    return labels2, num_labels2 - 1, stats2[1:, cv2.CC_STAT_AREA].tolist()


def object_level_counts(
    pred_mask_np: np.ndarray,
    gt_mask_np: np.ndarray,
    match_iou_threshold: float = 0.1,
    min_area: int = 1,
) -> Dict[str, int]:
    """
    按“缺陷数量”而不是按“像素面积”统计 TP / FP / FN。

    计算逻辑：
    1. 对预测 mask 和 GT mask 分别做连通域分析；
    2. 每个连通域视为一个缺陷实例；
    3. 若预测缺陷与某个 GT 缺陷的实例 IoU >= match_iou_threshold，则认为检测正确；
    4. 一个 GT 只能匹配一个预测，一个预测也只能匹配一个 GT；
    5. TP_objects = 匹配成功的缺陷个数；
       FP_objects = 未匹配到 GT 的预测缺陷个数；
       FN_objects = 未被预测匹配到的 GT 缺陷个数。
    """
    pred_labels, pred_num, _ = _connected_components_binary(pred_mask_np, min_area=min_area)
    gt_labels, gt_num, _ = _connected_components_binary(gt_mask_np, min_area=min_area)

    if pred_num == 0 and gt_num == 0:
        return {
            "tp_objects": 0,
            "fp_objects": 0,
            "fn_objects": 0,
            "pred_objects": 0,
            "gt_objects": 0,
        }

    if pred_num == 0:
        return {
            "tp_objects": 0,
            "fp_objects": 0,
            "fn_objects": int(gt_num),
            "pred_objects": 0,
            "gt_objects": int(gt_num),
        }

    if gt_num == 0:
        return {
            "tp_objects": 0,
            "fp_objects": int(pred_num),
            "fn_objects": 0,
            "pred_objects": int(pred_num),
            "gt_objects": 0,
        }

    pairs = []
    for p_id in range(1, pred_num + 1):
        pred_obj = (pred_labels == p_id)
        pred_area = int(pred_obj.sum())
        if pred_area == 0:
            continue

        for g_id in range(1, gt_num + 1):
            gt_obj = (gt_labels == g_id)
            gt_area = int(gt_obj.sum())
            if gt_area == 0:
                continue

            inter = int(np.logical_and(pred_obj, gt_obj).sum())
            if inter == 0:
                continue
            union = pred_area + gt_area - inter
            obj_iou = inter / (union + 1e-6)
            if obj_iou >= match_iou_threshold:
                pairs.append((obj_iou, p_id, g_id))

    # 按 IoU 从大到小贪心匹配，保证一对一
    pairs.sort(reverse=True, key=lambda x: x[0])
    matched_pred = set()
    matched_gt = set()

    for obj_iou, p_id, g_id in pairs:
        if p_id in matched_pred or g_id in matched_gt:
            continue
        matched_pred.add(p_id)
        matched_gt.add(g_id)

    tp = len(matched_gt)
    fp = pred_num - len(matched_pred)
    fn = gt_num - len(matched_gt)

    return {
        "tp_objects": int(tp),
        "fp_objects": int(fp),
        "fn_objects": int(fn),
        "pred_objects": int(pred_num),
        "gt_objects": int(gt_num),
    }


# ============================================================================
# 6. 评估指标
# ============================================================================

@torch.no_grad()
def evaluate(model: nn.Module, val_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    """
    验证阶段评估：

    - IoU：仍然按照像素面积计算，即 TP_pixels / (TP_pixels + FP_pixels + FN_pixels)；
    - Recall / Precision：按照缺陷数量计算，即基于连通域实例数量统计。

    缺陷数量统计逻辑：
    1. 对预测 mask 和 GT mask 分别做连通域分析；
    2. 每个连通域视为一个缺陷实例；
    3. 若预测缺陷与 GT 缺陷的实例 IoU >= 0.1，则认为该缺陷被正确检测；
    4. 一个预测缺陷只能匹配一个 GT 缺陷，一个 GT 缺陷也只能被匹配一次。

    因此：
    - IoU 反映预测掩码与 GT 的像素面积重叠程度；
    - Recall 反映真实缺陷数量中被检出的比例；
    - Precision 反映预测缺陷数量中真正正确的比例。
    """
    model.eval()

    thresholds = [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70]

    all_probs: List[torch.Tensor] = []
    all_masks: List[torch.Tensor] = []

    for batch in tqdm(val_loader, desc="Evaluating", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        logits = model(images)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.detach().cpu())
        all_masks.append(masks.detach().cpu())

    if len(all_probs) == 0:
        return {
            "iou": 0.0,
            "recall": 0.0,
            "precision": 0.0,
            "threshold": 0.5,
            "pr_auc": 0.0,
            "tp_pixels": 0,
            "fp_pixels": 0,
            "fn_pixels": 0,
            "tp_objects": 0,
            "fp_objects": 0,
            "fn_objects": 0,
            "pred_objects": 0,
            "gt_objects": 0,
        }

    probs_all = torch.cat(all_probs, dim=0)   # [N, 1, H, W]
    masks_all = torch.cat(all_masks, dim=0)   # [N, 1, H, W]

    best_result = {
        "iou": 0.0,
        "recall": 0.0,
        "precision": 0.0,
        "threshold": 0.5,
        "tp_pixels": 0,
        "fp_pixels": 0,
        "fn_pixels": 0,
        "tp_objects": 0,
        "fp_objects": 0,
        "fn_objects": 0,
        "pred_objects": 0,
        "gt_objects": 0,
    }

    # 选择 pixel IoU 最优阈值；该阈值下的 Recall/Precision 用缺陷数量统计。
    for threshold in thresholds:
        tp_pixels_total = 0.0
        fp_pixels_total = 0.0
        fn_pixels_total = 0.0

        tp_obj_total = 0
        fp_obj_total = 0
        fn_obj_total = 0
        pred_obj_total = 0
        gt_obj_total = 0

        for i in range(probs_all.shape[0]):
            pred_np = (probs_all[i, 0].numpy() > threshold).astype(np.uint8)
            gt_np = (masks_all[i, 0].numpy() > 0).astype(np.uint8)

            # 像素面积 IoU
            tp_pixels = float(np.logical_and(pred_np == 1, gt_np == 1).sum())
            fp_pixels = float(np.logical_and(pred_np == 1, gt_np == 0).sum())
            fn_pixels = float(np.logical_and(pred_np == 0, gt_np == 1).sum())

            tp_pixels_total += tp_pixels
            fp_pixels_total += fp_pixels
            fn_pixels_total += fn_pixels

            # 缺陷数量 Recall / Precision
            counts = object_level_counts(
                pred_mask_np=pred_np,
                gt_mask_np=gt_np,
                match_iou_threshold=0.1,
                min_area=1,
            )

            tp_obj_total += counts["tp_objects"]
            fp_obj_total += counts["fp_objects"]
            fn_obj_total += counts["fn_objects"]
            pred_obj_total += counts["pred_objects"]
            gt_obj_total += counts["gt_objects"]

        pixel_iou = tp_pixels_total / (tp_pixels_total + fp_pixels_total + fn_pixels_total + 1e-6)
        object_recall = tp_obj_total / (tp_obj_total + fn_obj_total + 1e-6)
        object_precision = tp_obj_total / (tp_obj_total + fp_obj_total + 1e-6)

        if pixel_iou > best_result["iou"]:
            best_result = {
                "iou": float(pixel_iou),
                "recall": float(object_recall),
                "precision": float(object_precision),
                "threshold": float(threshold),
                "tp_pixels": int(tp_pixels_total),
                "fp_pixels": int(fp_pixels_total),
                "fn_pixels": int(fn_pixels_total),
                "tp_objects": int(tp_obj_total),
                "fp_objects": int(fp_obj_total),
                "fn_objects": int(fn_obj_total),
                "pred_objects": int(pred_obj_total),
                "gt_objects": int(gt_obj_total),
            }

    # PR-AUC 仍然按像素概率计算，作为概率排序能力参考。
    y_true = masks_all.reshape(-1).numpy().astype(np.uint8)
    y_score = probs_all.reshape(-1).numpy().astype(np.float32)

    if len(np.unique(y_true)) < 2:
        pr_auc = 0.0
    else:
        pr_auc = float(average_precision_score(y_true, y_score))

    dice_val = 2 * best_result["tp_pixels"] / (2 * best_result["tp_pixels"] + best_result["fp_pixels"] + best_result["fn_pixels"] + 1e-6)
    best_result["dice"] = float(dice_val)
    best_result["pr_auc"] = pr_auc
    return best_result

# ============================================================================
# 7. 训练
# ============================================================================

def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    loss_type: str = "hybrid",
) -> float:
    model.train()

    # 冻结模块保持 eval 更稳妥
    model.mask_decoder.eval()
    model.prompt_encoder.eval()

    total_loss = 0.0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)

    for batch in pbar:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        if loss_type == "iou":
            loss = iou_loss(logits, masks)
        else:
            loss = hybrid_defect_loss(logits, masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / max(len(train_loader), 1)


# ============================================================================
# 8. 主函数
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="WRT-SAM for Chip Defect Detection (paper-style enhanced)")

    # 数据
    parser.add_argument("--train_images", type=str, required=True, help="训练图像目录")
    parser.add_argument("--train_masks", type=str, required=True, help="训练掩码目录")
    parser.add_argument("--val_images", type=str, default=None, help="验证图像目录")
    parser.add_argument("--val_masks", type=str, default=None, help="验证掩码目录")

    # 模型
    parser.add_argument("--sam_checkpoint", type=str, required=True, help="SAM checkpoint 路径")
    parser.add_argument("--model_type", type=str, default="vit_b", choices=["vit_b", "vit_l", "vit_h"])
    parser.add_argument("--mode", type=str, default="full", choices=["baseline", "fpg", "mspg", "full"],
                        help="论文消融模式")

    # 预处理
    parser.add_argument("--sam_input_size", type=int, default=1024, help="送入 SAM 的输入尺寸")
    parser.add_argument(
        "--preprocess_mode",
        type=str,
        default="paper640",
        choices=["square", "paper640", "pad_square"],
        help="预处理方式：square 直接拉伸；paper640 宽度中心裁剪/填充；pad_square 不裁剪、等比例缩放并补边"
    )
    parser.add_argument("--crop_width", type=int, default=640, help="paper640 模式下的目标宽度")
    parser.add_argument("--force_gray_to_rgb", action="store_true",
                        help="先转灰度再复制到3通道，更贴近灰度场景")
    parser.add_argument("--mask_dilate_iter", type=int, default=0,
                        help="GT 缺陷区域膨胀次数。默认 0 表示不膨胀；需要增强细小缺陷监督时可设为 1")

    # 训练
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-2)
    parser.add_argument("--min_lr", type=float, default=1e-7)

    # 断点续训
    parser.add_argument("--resume_checkpoint", type=str, default=None,
                        help="断点续训 checkpoint 路径，例如 checkpoint_epoch150.pth 或 best_model.pth")
    parser.add_argument("--auto_resume", action="store_true",
                        help="自动从 output_dir 中寻找最新 checkpoint_epoch*.pth 继续训练；找不到则尝试 best_model.pth")
    parser.add_argument("--resume_lr", type=float, default=None,
                        help="续训时手动覆盖 optimizer 学习率。建议从很小学习率继续，如 2e-5 或 1e-5")
    parser.add_argument("--resume_no_optimizer", action="store_true",
                        help="只加载模型权重，不加载 optimizer/scheduler 状态。用于从 best_model 微调时")
    parser.add_argument("--resume_log_mode", type=str, default="append", choices=["append", "restart"],
                        help="续训日志处理方式：append=接着原 train_log.json 追加；restart=重新记录日志")
    parser.add_argument("--loss_type", type=str, default="hybrid", choices=["hybrid", "iou"],
                        help="hybrid=加权BCE+Dice+IoU，iou=原始IoU Loss")
    parser.add_argument("--train_mask_decoder", action="store_true",
                        help="解冻 Mask Decoder 参与训练。小数据/细缺陷建议开启")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    # 输出
    parser.add_argument("--output_dir", type=str, default="./wrt_sam_results")

    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_dir)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print("\n" + "=" * 72)
    print("WRT-SAM Training for Chip Defect Detection")
    print("=" * 72)
    print(f"Device: {device}")
    print(f"Mode: {args.mode}")
    print(f"Preprocess: {args.preprocess_mode}")
    print("=" * 72)

    print("\n[1/4] Building model...")
    model = WRTSAM(
        sam_checkpoint=args.sam_checkpoint,
        model_type=args.model_type,
        device=str(device),
        mode=args.mode,
        freeze_mask_decoder=not args.train_mask_decoder,
    )

    print("\n[2/4] Loading datasets...")
    full_dataset = ChipDefectDataset(
        image_dir=args.train_images,
        mask_dir=args.train_masks,
        sam_input_size=args.sam_input_size,
        preprocess_mode=args.preprocess_mode,
        crop_width=args.crop_width,
        force_gray_to_rgb=args.force_gray_to_rgb,
        mask_dilate_iter=args.mask_dilate_iter,
    )

    if args.val_images and args.val_masks:
        train_dataset = full_dataset
        val_dataset = ChipDefectDataset(
            image_dir=args.val_images,
            mask_dir=args.val_masks,
            sam_input_size=args.sam_input_size,
            preprocess_mode=args.preprocess_mode,
            crop_width=args.crop_width,
            force_gray_to_rgb=args.force_gray_to_rgb,
        )
        print("[INFO] Using explicit validation set.")
    else:
        # 当前版本假设数据集全部为缺陷图，因此直接随机 8:2 划分
        dataset_size = len(full_dataset)
        train_size = int(0.8 * dataset_size)
        val_size = dataset_size - train_size

        generator = torch.Generator().manual_seed(args.seed)
        train_dataset, val_dataset = random_split(
            full_dataset,
            [train_size, val_size],
            generator=generator,
        )

        print(f"[INFO] 数据集总数: {dataset_size} 张（默认全部为缺陷图）")
        print(f"[INFO] 训练集: {len(train_dataset)} 张，验证集: {len(val_dataset)} 张")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False,
    )

    print("\n[3/4] Setting up optimizer...")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.min_lr,
    )

    # ---------------------------------------------------------------------
    # 断点续训：必须在 model / optimizer / scheduler 都创建之后执行
    # ---------------------------------------------------------------------
    start_epoch = 1
    best_iou = -1.0
    log_history: List[Dict[str, float]] = []

    resume_path = args.resume_checkpoint
    if args.auto_resume and resume_path is None:
        resume_path = find_latest_checkpoint(args.output_dir)
        if resume_path is None:
            print(f"[WARN] --auto_resume enabled, but no checkpoint found in {args.output_dir}")

    if resume_path is not None:
        if not os.path.exists(resume_path):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")

        print(f"\n[Resume] Loading checkpoint: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)

        if "model_state_dict" not in checkpoint:
            raise KeyError("checkpoint 中没有 model_state_dict，无法续训。")

        # 若 mode 与 checkpoint 完全一致，strict=True 最稳；若你临时换了 mode，可手动改为 strict=False。
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        if len(missing_keys) > 0:
            print(f"[WARN] Missing keys when loading model: {missing_keys[:10]} ... total={len(missing_keys)}")
        if len(unexpected_keys) > 0:
            print(f"[WARN] Unexpected keys when loading model: {unexpected_keys[:10]} ... total={len(unexpected_keys)}")

        if not args.resume_no_optimizer and "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print("[Resume] Optimizer state loaded.")
        elif args.resume_no_optimizer:
            print("[Resume] Skip optimizer state because --resume_no_optimizer is enabled.")
        else:
            print("[WARN] checkpoint 中没有 optimizer_state_dict，将只从模型权重继续。")

        if (not args.resume_no_optimizer) and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("[Resume] Scheduler state loaded.")
        else:
            # 兼容旧版 checkpoint：旧代码没有保存 scheduler_state_dict。
            # 设置 last_epoch，让后续 scheduler.step() 从对应 epoch 附近继续，而不是从 0 重新调度。
            # 若旧 checkpoint 已经把 lr 降到很小，建议命令中加 --resume_lr 重新设定一个小学习率。
            scheduler.last_epoch = int(checkpoint.get("epoch", 0))
            print("[WARN] checkpoint 中没有 scheduler_state_dict，已根据 epoch 粗略恢复 scheduler 进度。")

        if args.resume_lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.resume_lr
            print(f"[Resume] Override optimizer lr to {args.resume_lr:.8f}")

        ckpt_epoch = int(checkpoint.get("epoch", 0))
        start_epoch = ckpt_epoch + 1
        best_iou = float(checkpoint.get("best_iou", checkpoint.get("metrics", {}).get("iou", -1.0)))

        if args.resume_log_mode == "append":
            log_path = os.path.join(args.output_dir, "train_log.json")
            log_history = load_json_log(log_path)
            # 防止重复追加：只保留小于 start_epoch 的历史记录
            log_history = [r for r in log_history if int(r.get("epoch", 0)) < start_epoch]
            if len(log_history) > 0:
                best_iou = max(best_iou, max(float(r.get("val_iou", -1.0)) for r in log_history))
            print(f"[Resume] Loaded {len(log_history)} old log records. start_epoch={start_epoch}, best_iou={best_iou:.4f}")
        else:
            print("[Resume] Log mode is restart; old train_log.json will be overwritten.")

        if start_epoch > args.epochs:
            raise ValueError(
                f"当前 checkpoint 已训练到 epoch={ckpt_epoch}，但 --epochs={args.epochs}。"
                f"如果要从 {ckpt_epoch} 继续 50 轮，应把 --epochs 设置为 {ckpt_epoch + 50}。"
            )

    print("\n[4/4] Start training...")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Min LR: {args.min_lr}")
    print(f"Loss type: {args.loss_type}")
    print(f"Train mask decoder: {args.train_mask_decoder}")
    print(f"Mask dilate iter: {args.mask_dilate_iter}")
    print(f"Output dir: {args.output_dir}")
    if resume_path is not None:
        print(f"Resume checkpoint: {resume_path}")
        print(f"Start epoch: {start_epoch}")
    print("")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, device, epoch, loss_type=args.loss_type)
        metrics = evaluate(model, val_loader, device)

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch [{epoch:03d}/{args.epochs:03d}] "
            f"loss={train_loss:.4f} "
            f"iou={metrics['iou']:.4f} dice={metrics['dice']:.4f} "
            f"recall={metrics['recall']:.4f} "
            f"precision={metrics['precision']:.4f} "
            f"pixTP={metrics.get('tp_pixels', 0)} "
            f"pixFP={metrics.get('fp_pixels', 0)} "
            f"pixFN={metrics.get('fn_pixels', 0)} "
            f"objTP={metrics.get('tp_objects', 0)} "
            f"objFP={metrics.get('fp_objects', 0)} "
            f"objFN={metrics.get('fn_objects', 0)} "
            f"pr_auc={metrics['pr_auc']:.4f} "
            f"thr={metrics['threshold']:.2f} "
            f"lr={current_lr:.8f}"
        )

        record = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_iou": float(metrics["iou"]),
            "val_dice": float(metrics["dice"]),
            "val_recall": float(metrics["recall"]),
            "val_precision": float(metrics["precision"]),
            "val_pr_auc": float(metrics["pr_auc"]),
            "threshold": float(metrics["threshold"]),
            "tp_pixels": int(metrics.get("tp_pixels", 0)),
            "fp_pixels": int(metrics.get("fp_pixels", 0)),
            "fn_pixels": int(metrics.get("fn_pixels", 0)),
            "tp_objects": int(metrics.get("tp_objects", 0)),
            "fp_objects": int(metrics.get("fp_objects", 0)),
            "fn_objects": int(metrics.get("fn_objects", 0)),
            "pred_objects": int(metrics.get("pred_objects", 0)),
            "gt_objects": int(metrics.get("gt_objects", 0)),
            "lr": float(current_lr),
        }
        log_history.append(record)

        with open(os.path.join(args.output_dir, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump(log_history, f, indent=2, ensure_ascii=False)

        if metrics["iou"] > best_iou:
            best_iou = metrics["iou"]
            best_path = os.path.join(args.output_dir, "best_model.pth")
            save_training_checkpoint(
                path=best_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                metrics=metrics,
                args=args,
                best_iou=best_iou,
            )
            print(
                f"  ✓ Saved best model to {best_path} "
                f"(IoU={metrics['iou']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, thr={metrics['threshold']:.2f})"
            )

        if epoch % 10 == 0:
            ckpt_path = os.path.join(args.output_dir, f"checkpoint_epoch{epoch}.pth")
            save_training_checkpoint(
                path=ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                metrics=metrics,
                args=args,
                best_iou=best_iou,
            )
            print(f"  ✓ Saved checkpoint to {ckpt_path}")

        scheduler.step()

    print("\n" + "=" * 72)
    print("Training Complete")
    print(f"Best IoU: {best_iou:.4f}")
    print(f"Results saved to: {args.output_dir}")
    print("=" * 72 + "\n")



if __name__ == "__main__":
    main()
