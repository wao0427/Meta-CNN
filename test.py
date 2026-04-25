"""
测试/评估脚本
"""

import os
import argparse
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import json

from models import MateCNNet, SimpleResNetEncoder, Res2NetEncoder
from datasets.polyp_dataset import PolypDataset
from utils import calculate_metrics


def parse_args():
    parser = argparse.ArgumentParser(description='Test Mate-CNN')
    parser.add_argument('--test_dir', type=str,
                       default='/home/yantao/work2025/Meta-CNN/datasets/TestDB',
                       help='测试数据目录（包含多个子数据集）')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='模型checkpoint路径')
    parser.add_argument('--img_size', type=int, default=352,
                       help='输入图像大小')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载线程数')
    parser.add_argument('--backbone', type=str, default='res2net50',
                       choices=['resnet34', 'resnet50', 'res2net50'],
                       help='CNN骨干网络')
    parser.add_argument('--res2net_base_width', type=int, default=26,
                       help='Res2Net base width (仅当backbone=res2net50时有效)')
    parser.add_argument('--res2net_scale', type=int, default=4,
                       help='Res2Net scale (仅当backbone=res2net50时有效)')
    parser.add_argument('--res2net_weights', type=str,
                       default='/home/yantao/work2025/Meta-CNN/res2net50_v1b_26w_4s-3cf99910.pth',
                       help='Res2Net 本地权重文件路径')
    parser.add_argument('--embed_dim', type=int, default=256,
                       help='特征嵌入维度')
    parser.add_argument('--num_heads', type=int, default=4,
                       help='注意力头数')
    parser.add_argument('--num_prototypes', type=int, default=16,
                       help='原型数量')
    parser.add_argument('--save_pred', action='store_true',
                       help='是否保存预测结果')
    parser.add_argument('--save_dir', type=str, default='./results',
                       help='结果保存目录')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备')
    parser.add_argument('--imagenet_norm', type=str, default='auto',
                       choices=['auto', 'true', 'false'],
                       help='图像是否做 ImageNet 标准化：auto 从 checkpoint 推断，true/false 强制设置')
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


def get_model(backbone, embed_dim, num_heads, num_prototypes, device,
              res2net_base_width=26, res2net_scale=4, res2net_weights=None):
    """创建模型"""
    if backbone in ['resnet34', 'resnet50']:
        encoder = SimpleResNetEncoder(backbone=backbone, pretrained=False)
        if backbone == 'resnet34':
            in_channels_list = (64, 64, 128, 256)  # [1/2, 1/4, 1/8, 1/16]
        else:
            in_channels_list = (64, 256, 512, 1024)  # [1/2, 1/4, 1/8, 1/16]
    elif backbone == 'res2net50':
        encoder = Res2NetEncoder(
            base_width=res2net_base_width,
            scale=res2net_scale,
            weights_path=res2net_weights,
        )
        in_channels_list = (64, 256, 512, 1024)  # [1/2, 1/4, 1/8, 1/16]
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    
    model = MateCNNet(
        encoder, 
        in_channels_list=in_channels_list,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_prototypes=num_prototypes
    ).to(device)
    
    return model


def test_dataset(model, dataset, dataloader, device, dataset_name, save_pred=False, save_dir=None):
    """在单个数据集上测试"""
    model.eval()
    all_metrics = {
        'dice': [],
        'iou': [],
        'precision': [],
        'recall': [],
        'mae': []
    }
    
    predictions = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f'Testing {dataset_name}'):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            names = batch['name']
            
            # 前向传播
            seg_logit, _ = model(images)
            
            # 计算指标
            metrics, _ = calculate_metrics(seg_logit, masks)
            for k in all_metrics:
                all_metrics[k].append(metrics[k])
            
            # 保存预测结果
            if save_pred:
                seg_pred = torch.sigmoid(seg_logit).cpu().numpy()
                for i, name in enumerate(names):
                    predictions.append({
                        'name': name,
                        'pred': seg_pred[i]
                    })
    
    # 计算平均指标
    avg_metrics = {k: np.mean(v) for k, v in all_metrics.items()}
    std_metrics = {k: np.std(v) for k, v in all_metrics.items()}
    
    return avg_metrics, std_metrics, predictions


def main():
    args = parse_args()
    
    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 加载模型
    print(f'Loading checkpoint: {args.checkpoint}')
    model = get_model(
        args.backbone,
        args.embed_dim,
        args.num_heads,
        args.num_prototypes,
        device,
        res2net_base_width=args.res2net_base_width,
        res2net_scale=args.res2net_scale,
        res2net_weights=args.res2net_weights
    )
    
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    imagenet_norm_flag = resolve_imagenet_norm(args.imagenet_norm, checkpoint)
    print(f'Using ImageNet normalization: {imagenet_norm_flag}')
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f'Loaded checkpoint from epoch {checkpoint.get("epoch", "unknown")}')
    
    # 测试结果
    all_results = {}
    
    # 检查测试目录结构
    test_base = args.test_dir
    if os.path.isdir(test_base):
        # 如果TestDB包含多个子数据集
        subdirs = [d for d in os.listdir(test_base) 
                  if os.path.isdir(os.path.join(test_base, d))]
        
        if any(os.path.exists(os.path.join(test_base, d, 'images')) for d in subdirs):
            # 多个子数据集
            for subdir in subdirs:
                img_dir = os.path.join(test_base, subdir, 'images')
                mask_dir = os.path.join(test_base, subdir, 'masks')
                
                if os.path.exists(img_dir) and os.path.exists(mask_dir):
                    print(f'\nTesting on {subdir}...')
                    test_dataset_obj = PolypDataset(
                        image_dir=img_dir,
                        mask_dir=mask_dir,
                        img_size=(args.img_size, args.img_size),
                        augment=False,
                        extract_boundary=False,
                        imagenet_norm=imagenet_norm_flag,
                        return_raw=False
                    )
                    
                    test_loader = DataLoader(
                        test_dataset_obj,
                        batch_size=args.batch_size,
                        shuffle=False,
                        num_workers=args.num_workers,
                        pin_memory=True
                    )
                    
                    avg_metrics, std_metrics, predictions = test_dataset(
                        model, test_dataset_obj, test_loader, device, subdir,
                        save_pred=args.save_pred,
                        save_dir=args.save_dir
                    )
                    
                    all_results[subdir] = {
                        'avg': avg_metrics,
                        'std': std_metrics
                    }
                    
                    print(f'\n{subdir} Results:')
                    print(f'  Dice: {avg_metrics["dice"]:.4f} ± {std_metrics["dice"]:.4f}')
                    print(f'  IoU:  {avg_metrics["iou"]:.4f} ± {std_metrics["iou"]:.4f}')
                    print(f'  Precision: {avg_metrics["precision"]:.4f} ± {std_metrics["precision"]:.4f}')
                    print(f'  Recall:    {avg_metrics["recall"]:.4f} ± {std_metrics["recall"]:.4f}')
                    print(f'  MAE:  {avg_metrics["mae"]:.4f} ± {std_metrics["mae"]:.4f}')
        else:
            # 单个数据集（直接是images和masks目录）
            img_dir = os.path.join(test_base, 'images')
            mask_dir = os.path.join(test_base, 'masks')
            
            if os.path.exists(img_dir) and os.path.exists(mask_dir):
                print(f'\nTesting on TestDB...')
                test_dataset_obj = PolypDataset(
                    image_dir=img_dir,
                    mask_dir=mask_dir,
                    img_size=(args.img_size, args.img_size),
                    augment=False,
                extract_boundary=False,
                imagenet_norm=imagenet_norm_flag,
                return_raw=False
                )
                
                test_loader = DataLoader(
                    test_dataset_obj,
                    batch_size=args.batch_size,
                    shuffle=False,
                    num_workers=args.num_workers,
                    pin_memory=True
                )
                
                avg_metrics, std_metrics, predictions = test_dataset(
                    model, test_dataset_obj, test_loader, device, 'TestDB',
                    save_pred=args.save_pred,
                    save_dir=args.save_dir
                )
                
                all_results['TestDB'] = {
                    'avg': avg_metrics,
                    'std': std_metrics
                }
                
                print(f'\nTestDB Results:')
                print(f'  Dice: {avg_metrics["dice"]:.4f} ± {std_metrics["dice"]:.4f}')
                print(f'  IoU:  {avg_metrics["iou"]:.4f} ± {std_metrics["iou"]:.4f}')
                print(f'  Precision: {avg_metrics["precision"]:.4f} ± {std_metrics["precision"]:.4f}')
                print(f'  Recall:    {avg_metrics["recall"]:.4f} ± {std_metrics["recall"]:.4f}')
                print(f'  MAE:  {avg_metrics["mae"]:.4f} ± {std_metrics["mae"]:.4f}')
    
    # 保存结果
    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        results_file = os.path.join(args.save_dir, 'test_results.json')
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f'\nResults saved to {results_file}')
    
    # 打印总体结果
    if len(all_results) > 1:
        print('\n' + '='*50)
        print('Overall Results (Average across datasets):')
        print('='*50)
        overall_metrics = {}
        for k in ['dice', 'iou', 'precision', 'recall', 'mae']:
            values = [r['avg'][k] for r in all_results.values()]
            overall_metrics[k] = np.mean(values)
            print(f'  {k.capitalize()}: {overall_metrics[k]:.4f}')


if __name__ == '__main__':
    main()

