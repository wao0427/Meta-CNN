"""
Inference script: generate predicted masks and overlay images using trained Mate-CNN weights
"""

import os
import argparse
import torch
import numpy as np
import cv2
from torch.utils.data import DataLoader

from models import MateCNNet, SimpleResNetEncoder, Res2NetEncoder
from datasets import PolypDataset


IMGNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMGNET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def parse_args():
    parser = argparse.ArgumentParser(description='Mate-CNN inference script')
    parser.add_argument('--images_dir', type=str, required=True,
                        help='Directory containing input images')
    parser.add_argument('--masks_dir', type=str, default=None,
                        help='Directory containing GT masks (optional, needed only if dataset requires)')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to trained checkpoint')
    parser.add_argument('--output_dir', type=str, default='./infer_results',
                        help='Directory to save predictions')
    parser.add_argument('--img_size', type=int, default=352,
                        help='Input size (H=W)')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for inference')
    parser.add_argument('--backbone', type=str, default='res2net50',
                        choices=['resnet34', 'resnet50', 'res2net50'],
                        help='Backbone type used in training')
    parser.add_argument('--res2net_base_width', type=int, default=26,
                        help='Res2Net base width (only used when backbone=res2net50)')
    parser.add_argument('--res2net_scale', type=int, default=4,
                        help='Res2Net scale (only used when backbone=res2net50)')
    parser.add_argument('--res2net_weights', type=str,
                        default='/home/yantao/work2025/Meta-CNN/res2net50_v1b_26w_4s-3cf99910.pth',
                        help='Local Res2Net weights path (used when backbone=res2net50)')
    parser.add_argument('--embed_dim', type=int, default=256,
                        help='Embed dimension (must match training)')
    parser.add_argument('--num_heads', type=int, default=4,
                        help='Number of attention heads (must match training)')
    parser.add_argument('--num_prototypes', type=int, default=16,
                        help='Number of MateFormer prototypes (must match training)')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device for inference')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Threshold for binarizing masks')
    parser.add_argument('--imagenet_norm', type=str, default='auto',
                        choices=['auto', 'true', 'false'],
                        help='ImageNet 归一化：auto 从 checkpoint 推断，true/false 强制设置')
    return parser.parse_args()


def resolve_imagenet_norm(flag_value, checkpoint):
    flag_value = flag_value.lower()
    if flag_value == 'true':
        return True
    if flag_value == 'false':
        return False
    if isinstance(checkpoint, dict) and 'imagenet_norm' in checkpoint:
        return bool(checkpoint['imagenet_norm'])
    print('[Warn] checkpoint 未包含 imagenet_norm 标记，默认使用 False 以兼容旧模型')
    return False


def build_model(args, device):
    if args.backbone in ['resnet34', 'resnet50']:
        encoder = SimpleResNetEncoder(backbone=args.backbone, pretrained=False)
        if args.backbone == 'resnet34':
            in_channels_list = (64, 64, 128, 256)  # [1/2, 1/4, 1/8, 1/16]
        else:
            in_channels_list = (64, 256, 512, 1024)  # [1/2, 1/4, 1/8, 1/16]
    elif args.backbone == 'res2net50':
        encoder = Res2NetEncoder(
            base_width=args.res2net_base_width,
            scale=args.res2net_scale,
            weights_path=args.res2net_weights,
        )
        in_channels_list = (64, 256, 512, 1024)  # [1/2, 1/4, 1/8, 1/16]
    else:
        raise ValueError(f"Unsupported backbone: {args.backbone}")
    model = MateCNNet(
        encoder,
        in_channels_list=in_channels_list,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_prototypes=args.num_prototypes
    ).to(device)
    return model


def save_mask(mask_array, save_path):
    """保存二值化掩码（uint8, 0或255）"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, mask_array)


def save_probability(prob_array, save_path):
    """保存连续概率值（float32, 0-1之间）"""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # 获取基础文件名（不含扩展名）
    base_name = os.path.splitext(save_path)[0]
    # 保存为 .npy 格式以保留浮点精度（完整概率值，0-1之间）
    npy_path = base_name + '.npy'
    np.save(npy_path, prob_array.astype(np.float32))
    # 同时保存为 PNG 格式（uint16，0-65535范围，便于可视化）
    prob_uint16 = (prob_array * 65535).astype(np.uint16)
    cv2.imwrite(save_path, prob_uint16)


def tensor_to_uint8_image(image_tensor, imagenet_norm, raw_tensor=None):
    """
    将 tensor 转回 [0,255] uint8 图像
    - raw_tensor: 若提供，表示未归一化的原图 (0-1)
    """
    if raw_tensor is not None:
        img = raw_tensor.cpu().numpy()
    else:
        img = image_tensor.cpu().numpy()
        if imagenet_norm:
            img = img * IMGNET_STD + IMGNET_MEAN
    img = np.clip(img, 0.0, 1.0)
    img = (img * 255.0).astype(np.uint8).transpose(1, 2, 0)
    return img


def create_overlay(image_np, mask_array):
    overlay = image_np.copy()
    mask_bool = mask_array > 0
    overlay_color = np.array([0, 255, 0], dtype=np.uint8)  # green overlay
    alpha = 0.5
    overlay[mask_bool] = (alpha * overlay_color + (1 - alpha) * overlay[mask_bool]).astype(np.uint8)
    blended = cv2.addWeighted(image_np, 0.5, overlay, 0.5, 0)
    return blended


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    print(f'Loading checkpoint from {args.checkpoint}')
    model = build_model(args, device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    imagenet_norm_flag = resolve_imagenet_norm(args.imagenet_norm, checkpoint)
    print(f'Using ImageNet normalization: {imagenet_norm_flag}')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    if args.masks_dir is None:
        print('Warning: masks_dir not provided, using dummy zero masks for dataset compatibility')
        temp_mask_dir = os.path.join(args.images_dir, '..', 'dummy_masks')
        os.makedirs(temp_mask_dir, exist_ok=True)
        for img_name in os.listdir(args.images_dir):
            mask_path = os.path.join(temp_mask_dir, img_name)
            if not os.path.exists(mask_path):
                img_path = os.path.join(args.images_dir, img_name)
                if os.path.isfile(img_path):
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    cv2.imwrite(mask_path, np.zeros_like(img))
        mask_dir = temp_mask_dir
    else:
        mask_dir = args.masks_dir

    dataset = PolypDataset(
        image_dir=args.images_dir,
        mask_dir=mask_dir,
        img_size=(args.img_size, args.img_size),
        augment=False,
        extract_boundary=False,
        imagenet_norm=imagenet_norm_flag,
        return_raw=True
    )
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # 创建输出目录：二值化掩码、连续概率值、overlay
    mask_save_dir = os.path.join(args.output_dir, 'masks')
    prob_save_dir = os.path.join(args.output_dir, 'probs')
    overlay_save_dir = os.path.join(args.output_dir, 'overlay')
    os.makedirs(mask_save_dir, exist_ok=True)
    os.makedirs(prob_save_dir, exist_ok=True)
    os.makedirs(overlay_save_dir, exist_ok=True)

    print(f'Start inference on {len(dataset)} images...')
    print(f'  - Binary masks will be saved to: {mask_save_dir}')
    print(f'  - Probability maps will be saved to: {prob_save_dir}')
    print(f'  - Overlay images will be saved to: {overlay_save_dir}')
    
    with torch.no_grad():
        for batch in dataloader:
            images = batch['image'].to(device)
            names = batch['name']
            raw_images = batch.get('image_raw')
            logits, _ = model(images)
            probs = torch.sigmoid(logits)  # 连续概率值 (0-1)

            for idx, (img_tensor, prob_map, name) in enumerate(zip(batch['image'], probs, names)):
                # 获取连续概率值（numpy array, float32, 0-1）
                prob_np = prob_map.squeeze().cpu().numpy().astype(np.float32)
                
                # 1. 保存连续概率值（原始概率，未二值化）
                prob_path = os.path.join(prob_save_dir, name)
                save_probability(prob_np, prob_path)
                
                # 2. 保存二值化掩码（threshold后，0或255）
                mask_np = (prob_np >= args.threshold).astype(np.uint8) * 255
                mask_path = os.path.join(mask_save_dir, name)
                save_mask(mask_np, mask_path)

                # 3. 保存overlay可视化
                raw_tensor = raw_images[idx] if raw_images is not None else None
                image_np = tensor_to_uint8_image(img_tensor, imagenet_norm_flag, raw_tensor)
                overlay_img = create_overlay(image_np, mask_np > 0)
                overlay_path = os.path.join(overlay_save_dir, name)
                cv2.imwrite(overlay_path, cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR))

    print(f'\nInference completed!')
    print(f'  - Binary masks (uint8, 0/255): {mask_save_dir}')
    print(f'  - Probability maps (float32, 0-1): {prob_save_dir}')
    print(f'    * .npy files: full precision float32 arrays')
    print(f'    * .png files: uint16 visualization (0-65535)')
    print(f'  - Overlay images: {overlay_save_dir}')


if __name__ == '__main__':
    main()
