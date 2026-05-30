#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WRT-SAM 推理脚本增强版

新增内容：
1. 额外保存 prediction_blue/：预测概率热力图（蓝色背景/红色高响应）
2. 额外保存 metrics/：每张图片的 IoU、Recall、Precision 文本和图片
3. 保存 metrics_summary.csv 与 results.json
4. 支持 --threshold 指定二值化阈值
5. 支持 --preprocess_mode square / pad_square，pad_square 与训练时“不裁剪、等比例缩放补边”一致
6. 推理时先将原图转换为灰度图，再复制为三通道灰度图输入模型；可视化与 overlay 也基于该三通道灰度图
"""

import os
import csv
import json
import importlib
import argparse

import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F
from torchvision import transforms


# =========================
# 1. 模型加载
# =========================

def build_model(model_module, checkpoint_path, sam_checkpoint, model_type='vit_b', mode='full', device='cuda'):
    module = importlib.import_module(model_module)
    WRTSAM = getattr(module, "WRTSAM")

    try:
        model = WRTSAM(
            sam_checkpoint=sam_checkpoint,
            model_type=model_type,
            device=device,
            mode=mode
        )
    except TypeError:
        print("[WARN] 当前模型构造函数不支持 mode 参数，已自动按旧版本方式加载。")
        model = WRTSAM(
            sam_checkpoint=sam_checkpoint,
            model_type=model_type,
            device=device
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        model.load_state_dict(checkpoint, strict=True)

    model.eval()
    print(f"[INFO] Loaded model from {checkpoint_path}")
    print(f"[INFO] Model module: {model_module}")
    print(f"[INFO] Inference mode: {mode}")

    if isinstance(checkpoint, dict) and "metrics" in checkpoint:
        metrics = checkpoint["metrics"]
        msg = []
        for k in ["iou", "recall", "precision", "pr_auc", "threshold"]:
            if k in metrics:
                if isinstance(metrics[k], (int, float)):
                    msg.append(f"{k}: {metrics[k]:.4f}")
                else:
                    msg.append(f"{k}: {metrics[k]}")
        if msg:
            print("[INFO] Checkpoint metrics -> " + ", ".join(msg))

    return model


# =========================
# 2. 预处理与后处理
# =========================

def resize_longest_side_and_pad(image, target_size=1024, pad_value=0, interpolation=cv2.INTER_LINEAR):
    h, w = image.shape[:2]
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
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=pad_value
        )
    else:
        padded = cv2.copyMakeBorder(
            resized, pad_top, pad_bottom, pad_left, pad_right,
            cv2.BORDER_CONSTANT, value=(pad_value, pad_value, pad_value)
        )

    meta = {
        "orig_h": h,
        "orig_w": w,
        "new_h": new_h,
        "new_w": new_w,
        "pad_top": pad_top,
        "pad_left": pad_left,
        "target_size": target_size,
        "preprocess_mode": "pad_square",
    }
    return padded, meta


def preprocess_image(image_path, image_size=1024, preprocess_mode="pad_square"):
    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ValueError(f"Cannot load image: {image_path}")

    # 关键修改：
    # 推理时先转为单通道灰度图，再复制为三通道灰度图。
    # 这样模型输入仍满足 SAM 的 3 通道要求，同时避免彩色信息干扰异常响应。
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    original_size = image.shape[:2]

    if preprocess_mode == "pad_square":
        proc_image, meta = resize_longest_side_and_pad(
            image, target_size=image_size, pad_value=0, interpolation=cv2.INTER_LINEAR
        )
    elif preprocess_mode == "square":
        proc_image = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
        meta = {
            "orig_h": original_size[0],
            "orig_w": original_size[1],
            "target_size": image_size,
            "preprocess_mode": "square",
        }
    else:
        raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    image_tensor = transform(Image.fromarray(proc_image)).unsqueeze(0)
    return image_tensor, image, original_size, meta


def postprocess_mask_to_original(pred_mask, original_size, meta):
    """
    pred_mask: [1,1,H,W] probability tensor at SAM input size.
    return: [1,1,orig_h,orig_w]
    """
    if meta.get("preprocess_mode") == "pad_square":
        pad_top = meta["pad_top"]
        pad_left = meta["pad_left"]
        new_h = meta["new_h"]
        new_w = meta["new_w"]
        pred_crop = pred_mask[:, :, pad_top:pad_top + new_h, pad_left:pad_left + new_w]
        pred_resized = F.interpolate(
            pred_crop,
            size=original_size,
            mode="bilinear",
            align_corners=False
        )
        return pred_resized

    pred_resized = F.interpolate(
        pred_mask,
        size=original_size,
        mode="bilinear",
        align_corners=False
    )
    return pred_resized


def find_gt_path(gt_dir, img_file):
    if not gt_dir:
        return None
    stem, _ = os.path.splitext(img_file)
    candidates = [
        img_file,
        stem + ".png",
        stem + ".jpg",
        stem + ".jpeg",
        stem + ".bmp",
        stem + "_mask.png",
        stem + "_gt.png",
    ]
    for c in candidates:
        p = os.path.join(gt_dir, c)
        if os.path.exists(p):
            return p
    return None


# =========================
# 3. 保存结果
# =========================

def save_overlay_only(image, pred_prob_np, save_path, alpha=0.5, threshold=0.5):
    image_norm = image.astype(np.float32) / 255.0
    pred_binary = (pred_prob_np > threshold).astype(np.uint8)

    overlay = image_norm.copy()
    overlay[pred_binary > 0] = (
        overlay[pred_binary > 0] * (1 - alpha) + np.array([1.0, 0.0, 0.0]) * alpha
    )

    overlay_uint8 = (overlay * 255).astype(np.uint8)
    overlay_bgr = cv2.cvtColor(overlay_uint8, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, overlay_bgr)


def save_prediction_blue(pred_prob_np, save_path):
    """
    保存蓝色预测概率图：低概率为蓝色，高概率逐渐变红。
    """
    prob_uint8 = np.clip(pred_prob_np * 255, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(prob_uint8, cv2.COLORMAP_JET)
    cv2.imwrite(save_path, heatmap)


def compute_metrics(pred_prob_np, gt_mask, threshold=0.5):
    if gt_mask is None:
        return None

    pred_binary = (pred_prob_np > threshold).astype(np.uint8)
    gt_binary = (gt_mask > 0).astype(np.uint8)

    tp = int((pred_binary * gt_binary).sum())
    fp = int((pred_binary * (1 - gt_binary)).sum())
    fn = int(((1 - pred_binary) * gt_binary).sum())
    pred_pixels = int(pred_binary.sum())
    gt_pixels = int(gt_binary.sum())

    iou = tp / (tp + fp + fn + 1e-6)
    recall = tp / (tp + fn + 1e-6)
    precision = tp / (tp + fp + 1e-6)

    return {
        "tp_pixels": tp,
        "fp_pixels": fp,
        "fn_pixels": fn,
        "pred_pixels": pred_pixels,
        "gt_pixels": gt_pixels,
        "iou": float(iou),
        "recall": float(recall),
        "precision": float(precision),
    }


def save_metric_text_and_image(metrics, txt_path, png_path, filename, threshold):
    if metrics is None:
        text = (
            f"Filename: {filename}\n"
            f"Threshold: {threshold:.4f}\n"
            f"GT: None\n"
            f"IoU: N/A\n"
            f"Recall: N/A\n"
            f"Precision: N/A\n"
        )
    else:
        text = (
            f"Filename: {filename}\n"
            f"Threshold: {threshold:.4f}\n"
            f"IoU: {metrics['iou']:.4f}\n"
            f"Recall: {metrics['recall']:.4f}\n"
            f"Precision: {metrics['precision']:.4f}\n"
            f"TP pixels: {metrics['tp_pixels']}\n"
            f"FP pixels: {metrics['fp_pixels']}\n"
            f"FN pixels: {metrics['fn_pixels']}\n"
            f"Pred pixels: {metrics['pred_pixels']}\n"
            f"GT pixels: {metrics['gt_pixels']}\n"
        )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.axis("off")
    ax.text(0.02, 0.98, text, va="top", ha="left", fontsize=11, family="monospace")
    plt.tight_layout()
    plt.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close()


def visualize_result(image, pred_prob_np, gt_mask=None, save_path=None, threshold=0.5):
    image_norm = image.astype(np.float32) / 255.0
    pred_binary = (pred_prob_np > threshold).astype(np.uint8)

    overlay = image_norm.copy()
    overlay[pred_binary > 0] = overlay[pred_binary > 0] * 0.5 + np.array([1.0, 0.0, 0.0]) * 0.5

    if gt_mask is not None:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))

        axes[0, 0].imshow(image_norm)
        axes[0, 0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(gt_mask, cmap='gray')
        axes[0, 1].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')

        axes[0, 2].imshow(pred_prob_np, cmap='jet')
        axes[0, 2].set_title('Prediction Probability', fontsize=14, fontweight='bold')
        axes[0, 2].axis('off')

        axes[1, 0].imshow(pred_binary, cmap='gray')
        axes[1, 0].set_title(f'Prediction Binary thr={threshold:.2f}', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')

        axes[1, 1].imshow(overlay)
        axes[1, 1].set_title('Overlay', fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')

        metrics = compute_metrics(pred_prob_np, gt_mask, threshold)
        axes[1, 2].axis('off')
        axes[1, 2].text(
            0.5, 0.5,
            f"IoU: {metrics['iou']:.4f}\n\nRecall: {metrics['recall']:.4f}\n\nPrecision: {metrics['precision']:.4f}",
            ha='center', va='center',
            fontsize=16, fontweight='bold',
            transform=axes[1, 2].transAxes
        )
    else:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(image_norm)
        axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
        axes[0].axis('off')

        axes[1].imshow(pred_prob_np, cmap='jet')
        axes[1].set_title('Prediction Probability', fontsize=14, fontweight='bold')
        axes[1].axis('off')

        axes[2].imshow(overlay)
        axes[2].set_title(f'Overlay thr={threshold:.2f}', fontsize=14, fontweight='bold')
        axes[2].axis('off')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


# =========================
# 4. 推理
# =========================

def infer_single_image(
    model,
    image_path,
    device,
    gt_path=None,
    save_path=None,
    overlay_path=None,
    pred_blue_path=None,
    metric_txt_path=None,
    metric_png_path=None,
    threshold=0.5,
    image_size=1024,
    preprocess_mode="pad_square",
):
    image_tensor, image, original_size, meta = preprocess_image(
        image_path,
        image_size=image_size,
        preprocess_mode=preprocess_mode,
    )
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        pred_mask = model(image_tensor)
        pred_mask = torch.sigmoid(pred_mask)

    pred_mask_resized = postprocess_mask_to_original(pred_mask, original_size, meta)
    pred_prob_np = pred_mask_resized[0, 0].detach().cpu().numpy()

    gt_mask = None
    if gt_path and os.path.exists(gt_path):
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is not None:
            gt_mask = cv2.resize(gt_mask, (original_size[1], original_size[0]), interpolation=cv2.INTER_NEAREST)

    if save_path:
        visualize_result(image, pred_prob_np, gt_mask, save_path, threshold=threshold)

    if overlay_path:
        save_overlay_only(image, pred_prob_np, overlay_path, threshold=threshold)

    if pred_blue_path:
        save_prediction_blue(pred_prob_np, pred_blue_path)

    metrics = compute_metrics(pred_prob_np, gt_mask, threshold=threshold)

    if metric_txt_path and metric_png_path:
        save_metric_text_and_image(
            metrics,
            txt_path=metric_txt_path,
            png_path=metric_png_path,
            filename=os.path.basename(image_path),
            threshold=threshold,
        )

    stats = {
        "max_score": float(pred_prob_np.max()),
        "mean_score": float(pred_prob_np.mean()),
        "has_defect": bool(pred_prob_np.max() > threshold),
        "threshold": float(threshold),
    }
    if metrics is not None:
        stats.update(metrics)
    else:
        stats.update({
            "iou": None,
            "recall": None,
            "precision": None,
            "tp_pixels": None,
            "fp_pixels": None,
            "fn_pixels": None,
            "pred_pixels": None,
            "gt_pixels": None,
        })
    return stats


def batch_inference(model, image_dir, output_dir, device, gt_dir=None, threshold=0.5, image_size=1024, preprocess_mode="pad_square"):
    os.makedirs(output_dir, exist_ok=True)

    vis_dir = os.path.join(output_dir, 'visualizations')
    overlay_dir = os.path.join(output_dir, 'overlays')
    pred_blue_dir = os.path.join(output_dir, 'prediction_blue')
    metrics_dir = os.path.join(output_dir, 'metrics')

    for d in [vis_dir, overlay_dir, pred_blue_dir, metrics_dir]:
        os.makedirs(d, exist_ok=True)

    image_files = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'))
    ])

    print(f"[INFO] Found {len(image_files)} images")
    results = []

    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        stem, _ = os.path.splitext(img_file)

        vis_save_path = os.path.join(vis_dir, f'{stem}_vis.png')
        overlay_save_path = os.path.join(overlay_dir, f'{stem}_overlay.png')
        pred_blue_path = os.path.join(pred_blue_dir, f'{stem}_prediction_blue.png')
        metric_txt_path = os.path.join(metrics_dir, f'{stem}_metrics.txt')
        metric_png_path = os.path.join(metrics_dir, f'{stem}_metrics.png')

        gt_path = find_gt_path(gt_dir, img_file) if gt_dir else None

        print(f"\n[Processing] {img_file}")
        try:
            stats = infer_single_image(
                model=model,
                image_path=img_path,
                device=device,
                gt_path=gt_path,
                save_path=vis_save_path,
                overlay_path=overlay_save_path,
                pred_blue_path=pred_blue_path,
                metric_txt_path=metric_txt_path,
                metric_png_path=metric_png_path,
                threshold=threshold,
                image_size=image_size,
                preprocess_mode=preprocess_mode,
            )
            stats['filename'] = img_file
            stats['gt_path'] = gt_path
            results.append(stats)

            print(f"  Max score: {stats['max_score']:.4f}")
            print(f"  Mean score: {stats['mean_score']:.4f}")
            print(f"  Has defect: {stats['has_defect']}")
            if stats.get("iou") is not None:
                print(f"  IoU: {stats['iou']:.4f}")
                print(f"  Recall: {stats['recall']:.4f}")
                print(f"  Precision: {stats['precision']:.4f}")
        except Exception as e:
            print(f"  Error: {e}")

    results_path = os.path.join(output_dir, 'results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    csv_path = os.path.join(output_dir, 'metrics_summary.csv')
    fieldnames = [
        'filename', 'gt_path', 'threshold', 'max_score', 'mean_score', 'has_defect',
        'iou', 'recall', 'precision', 'tp_pixels', 'fp_pixels', 'fn_pixels', 'pred_pixels', 'gt_pixels'
    ]
    with open(csv_path, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r.get(k) for k in fieldnames})

    print(f"\n[INFO] Results saved to {results_path}")
    print(f"[INFO] Metrics CSV: {csv_path}")
    print(f"[INFO] Visualizations: {vis_dir}")
    print(f"[INFO] Overlays: {overlay_dir}")
    print(f"[INFO] Prediction blue maps: {pred_blue_dir}")
    print(f"[INFO] Per-image metrics: {metrics_dir}")
    return results


# =========================
# 5. 主函数
# =========================

def main():
    parser = argparse.ArgumentParser(description='WRT-SAM inference with selectable mode + blue maps + per-image metrics')

    parser.add_argument('--checkpoint', type=str, required=True, help='训练好的模型 checkpoint 路径')
    parser.add_argument('--sam_checkpoint', type=str, required=True, help='SAM checkpoint 路径')
    parser.add_argument('--model_type', type=str, default='vit_b', choices=['vit_b', 'vit_l', 'vit_h'])
    parser.add_argument('--mode', type=str, default='full', choices=['baseline', 'fpg', 'mspg', 'full'],
                        help='推理模式，应与训练时保存的模型模式一致')
    parser.add_argument('--model_module', type=str, default='wrt_sam_chip_defect_only',
                        help='训练时使用的模型脚本模块名，不带 .py')

    parser.add_argument('--image', type=str, default=None, help='单张图像路径')
    parser.add_argument('--gt', type=str, default=None, help='单张图像对应 GT')
    parser.add_argument('--output', type=str, default='result.png', help='单张图像可视化输出路径')

    parser.add_argument('--image_dir', '--input_dir', dest='image_dir', type=str, default=None,
                        help='批量推理图像目录')
    parser.add_argument('--gt_dir', type=str, default=None, help='批量推理 GT 目录')
    parser.add_argument('--output_dir', type=str, default='./inference_results', help='批量推理输出目录')

    parser.add_argument('--threshold', type=float, default=0.5, help='预测概率二值化阈值，建议填写训练日志中的最佳 threshold')
    parser.add_argument('--sam_input_size', type=int, default=1024, help='SAM 输入尺寸')
    parser.add_argument('--preprocess_mode', type=str, default='pad_square', choices=['square', 'pad_square'],
                        help='推理预处理方式。若训练使用 pad_square，这里也应使用 pad_square')
    parser.add_argument('--gpu', type=int, default=0, help='GPU ID')
    args = parser.parse_args()

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"[INFO] Using device: {device}\n")
    print(f"[INFO] Threshold: {args.threshold}")
    print(f"[INFO] Preprocess mode: {args.preprocess_mode}")
    print("[INFO] Image mode: convert original image to grayscale, then replicate to 3 channels\n")

    model = build_model(
        model_module=args.model_module,
        checkpoint_path=args.checkpoint,
        sam_checkpoint=args.sam_checkpoint,
        model_type=args.model_type,
        mode=args.mode,
        device=str(device)
    )

    if args.image:
        base, ext = os.path.splitext(args.output)
        overlay_output = f"{base}_overlay{ext}"
        pred_blue_output = f"{base}_prediction_blue{ext}"
        metric_txt_output = f"{base}_metrics.txt"
        metric_png_output = f"{base}_metrics.png"

        stats = infer_single_image(
            model=model,
            image_path=args.image,
            device=device,
            gt_path=args.gt,
            save_path=args.output,
            overlay_path=overlay_output,
            pred_blue_path=pred_blue_output,
            metric_txt_path=metric_txt_output,
            metric_png_path=metric_png_output,
            threshold=args.threshold,
            image_size=args.sam_input_size,
            preprocess_mode=args.preprocess_mode,
        )

        print(f"\n{'=' * 40}")
        print("Results:")
        print(f"  Max score: {stats['max_score']:.4f}")
        print(f"  Mean score: {stats['mean_score']:.4f}")
        print(f"  Has defect: {stats['has_defect']}")
        if stats.get("iou") is not None:
            print(f"  IoU: {stats['iou']:.4f}")
            print(f"  Recall: {stats['recall']:.4f}")
            print(f"  Precision: {stats['precision']:.4f}")
        print(f"  Visualization: {args.output}")
        print(f"  Overlay: {overlay_output}")
        print(f"  Prediction blue: {pred_blue_output}")
        print(f"  Metrics txt: {metric_txt_output}")
        print(f"  Metrics png: {metric_png_output}")
        print(f"{'=' * 40}\n")

    elif args.image_dir:
        results = batch_inference(
            model=model,
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            device=device,
            gt_dir=args.gt_dir,
            threshold=args.threshold,
            image_size=args.sam_input_size,
            preprocess_mode=args.preprocess_mode,
        )
        defect_count = sum(1 for r in results if r['has_defect'])
        print(f"\n{'=' * 40}")
        print("Summary:")
        print(f"  Total images: {len(results)}")
        print(f"  Defects detected: {defect_count}")
        print(f"{'=' * 40}\n")
    else:
        print("[ERROR] Please specify either --image or --image_dir / --input_dir")


if __name__ == '__main__':
    main()
