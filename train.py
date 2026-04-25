"""
训练脚本
严格按照论文设置
"""

import os
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from tqdm import tqdm

from models import MateCNNet, SimpleResNetEncoder, Res2NetEncoder
from losses import SegBoundaryLoss
from datasets.polyp_dataset import PolypDataset
from utils import calculate_metrics


def build_dataset(root_dir, img_size, augment, extract_boundary, imagenet_norm):
    images_dir = os.path.join(root_dir, 'images')
    masks_dir = os.path.join(root_dir, 'masks')
    if os.path.isdir(images_dir) and os.path.isdir(masks_dir):
        return PolypDataset(
            image_dir=images_dir,
            mask_dir=masks_dir,
            img_size=(img_size, img_size),
            augment=augment,
            extract_boundary=extract_boundary,
            imagenet_norm=imagenet_norm,
            return_raw=False
        )

    sub_datasets = []
    if os.path.isdir(root_dir):
        for entry in sorted(os.listdir(root_dir)):
            entry_path = os.path.join(root_dir, entry)
            img_dir = os.path.join(entry_path, 'images')
            mask_dir = os.path.join(entry_path, 'masks')
            if os.path.isdir(img_dir) and os.path.isdir(mask_dir):
                sub_datasets.append(
                    PolypDataset(
                        image_dir=img_dir,
                        mask_dir=mask_dir,
                        img_size=(img_size, img_size),
                        augment=augment,
                        extract_boundary=extract_boundary,
                        imagenet_norm=imagenet_norm,
                        return_raw=False
                    )
                )
    if not sub_datasets:
        raise FileNotFoundError(f'Could not find images/masks under {root_dir}')
    return ConcatDataset(sub_datasets)


def parse_args():
    parser = argparse.ArgumentParser(description='Train Mate-CNN')
    parser.add_argument('--train_dir', type=str, 
                       default='/home/yantao/work2025/Meta-CNN/datasets/TrainDB',
                       help='训练数据目录')
    parser.add_argument('--img_size', type=int, default=352,
                       help='输入图像大小')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='batch size')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                       help='梯度累积步数（用于模拟更大的 batch size）')
    parser.add_argument('--use_amp', action='store_true',
                       help='使用混合精度训练（AMP）以减少显存占用')
    parser.add_argument('--epochs', type=int, default=200,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='初始学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='权重衰减')
    parser.add_argument('--lambda_b', type=float, default=1.0,
                       help='边界损失权重')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='数据加载线程数')
    parser.add_argument('--save_dir', type=str, default='./checkpoints',
                       help='模型保存目录')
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
    parser.add_argument('--imagenet_norm', dest='imagenet_norm', action='store_true',
                       help='是否对输入图像做 ImageNet 标准化')
    parser.add_argument('--no_imagenet_norm', dest='imagenet_norm', action='store_false',
                       help='关闭 ImageNet 标准化（兼容旧模型）')
    parser.set_defaults(imagenet_norm=True)
    parser.add_argument('--val_dir', type=str, default=None,
                       help='验证数据目录（可选，如果提供则每N个epoch验证一次）')
    parser.add_argument('--val_interval', type=int, default=5,
                       help='验证间隔（每N个epoch验证一次）')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的checkpoint路径')
    parser.add_argument('--device', type=str, default='cuda',
                       help='设备')
    return parser.parse_args()


def get_model(backbone, embed_dim, num_heads, num_prototypes, device,
              res2net_base_width=26, res2net_scale=4, res2net_weights=None):
    """创建模型"""
    if backbone in ['resnet34', 'resnet50']:
        encoder = SimpleResNetEncoder(backbone=backbone, pretrained=True)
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


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, 
                use_amp=False, gradient_accumulation_steps=1, scaler=None):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    loss_stats = {
        'seg_structure': 0.0,
        'bd_bce': 0.0,
    }
    
    pbar = tqdm(dataloader, desc=f'Epoch {epoch}')
    optimizer.zero_grad()  # Initialize gradients to zero before accumulation starts
    
    for batch_idx, batch in enumerate(pbar):
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)
        boundaries = batch['boundary'].to(device)
        
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            seg_logit, boundary_logit = model(images)
            loss, stats = criterion(seg_logit, boundary_logit, masks, boundaries)
            loss = loss / gradient_accumulation_steps  # 梯度累积时缩放损失
        
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        if (batch_idx + 1) % gradient_accumulation_steps == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
        
        total_loss += loss.item() * gradient_accumulation_steps  # 恢复原始损失值
        for k in loss_stats:
            loss_stats[k] += stats[k]
        
        pbar.set_postfix({
            'loss': f'{loss.item() * gradient_accumulation_steps:.4f}',
            'seg_struct': f'{stats["seg_structure"]:.4f}',
            'bd_bce': f'{stats["bd_bce"]:.4f}'
        })
    
    # Handle remaining gradients if dataloader size is not a multiple of accumulation steps
    if (batch_idx + 1) % gradient_accumulation_steps != 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()
    
    avg_loss = total_loss / len(dataloader)
    avg_stats = {k: v / len(dataloader) for k, v in loss_stats.items()}
    return avg_loss, avg_stats


def validate(model, dataloader, criterion, device, use_amp=False):
    """验证"""
    model.eval()
    total_loss = 0.0
    all_metrics = {
        'dice': [],
        'iou': [],
        'precision': [],
        'recall': [],
        'mae': []
    }
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Validating'):
            images = batch['image'].to(device)
            masks = batch['mask'].to(device)
            boundaries = batch['boundary'].to(device)
            
            # 前向传播
            with torch.cuda.amp.autocast(enabled=use_amp):
                seg_logit, boundary_logit = model(images)
                loss, _ = criterion(seg_logit, boundary_logit, masks, boundaries)
            
            total_loss += loss.item()
            
            # 计算指标
            metrics, _ = calculate_metrics(seg_logit, masks)
            for k in all_metrics:
                all_metrics[k].append(metrics[k])
    
    avg_loss = total_loss / len(dataloader)
    avg_metrics = {k: np.mean(v) for k, v in all_metrics.items()}
    return avg_loss, avg_metrics


def main():
    args = parse_args()

    resume_state = None
    if args.resume:
        if os.path.exists(args.resume):
            resume_state = torch.load(args.resume, map_location='cpu', weights_only=False)
            if isinstance(resume_state, dict) and 'imagenet_norm' in resume_state:
                args.imagenet_norm = resume_state['imagenet_norm']
                print(f'Loaded imagenet_norm flag from checkpoint: {args.imagenet_norm}')
        else:
            print(f'Warning: resume checkpoint not found at {args.resume}')
    
    # 创建保存目录
    os.makedirs(args.save_dir, exist_ok=True)
    
    # 设备
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # 清理 GPU 缓存（如果使用 CUDA）
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        print(f'GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB')
        print(f'GPU Memory Allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GB')
    
    # 数据集
    train_dataset = build_dataset(
        args.train_dir,
        img_size=args.img_size,
        augment=True,
        extract_boundary=True,
        imagenet_norm=args.imagenet_norm
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    print(f'Training samples: {len(train_dataset)}')
    print(f'ImageNet normalization: {args.imagenet_norm}')
    
    # 验证集（可选）
    val_loader = None
    if args.val_dir and os.path.exists(args.val_dir):
        val_dataset = build_dataset(
            args.val_dir,
            img_size=args.img_size,
            augment=False,
            extract_boundary=True,
            imagenet_norm=args.imagenet_norm
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True
        )
        print(f'Validation samples: {len(val_dataset)}')
    else:
        print('No validation set provided, skipping validation')
    
    # 模型
    model = get_model(
        args.backbone,
        args.embed_dim,
        args.num_heads,
        args.num_prototypes,
        device,
        res2net_base_width=args.res2net_base_width,
        res2net_scale=args.res2net_scale,
        res2net_weights=args.res2net_weights,
    )
    
    # 损失函数：结构感知 (wBCE+wIoU) + 边界 BCE
    criterion = SegBoundaryLoss(lambda_b=args.lambda_b)
    
    # 优化器
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )
    
    # 学习率调度器
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=1e-6
    )
    
    # 混合精度训练 scaler
    scaler = None
    if args.use_amp:
        scaler = torch.cuda.amp.GradScaler()
        print('Using mixed precision training (AMP)')
    
    if args.gradient_accumulation_steps > 1:
        print(f'Using gradient accumulation with {args.gradient_accumulation_steps} steps')
        print(f'Effective batch size: {args.batch_size * args.gradient_accumulation_steps}')
    
    # 恢复训练
    start_epoch = 0
    best_dice = 0.0
    if resume_state is not None:
        checkpoint = resume_state
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_dice = checkpoint.get('best_dice', 0.0)
        if args.use_amp and 'scaler_state_dict' in checkpoint:
            scaler.load_state_dict(checkpoint['scaler_state_dict'])
        print(f'Resumed from epoch {start_epoch}')
    
    # 训练循环
    print('Start training...')
    for epoch in range(start_epoch, args.epochs):
        # 训练
        train_loss, train_stats = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            use_amp=args.use_amp,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            scaler=scaler
        )
        
        # 更新学习率
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # 打印训练信息
        print(f'\nEpoch {epoch+1}/{args.epochs}:')
        print(f'  Train Loss: {train_loss:.4f}')
        print(f'  Seg Structure: {train_stats["seg_structure"]:.4f}')
        print(f'  Boundary BCE: {train_stats["bd_bce"]:.4f}')
        print(f'  LR: {current_lr:.6f}')
        
        # 验证（如果提供了验证集且到了验证间隔）
        val_dice = None
        if val_loader is not None and (epoch + 1) % args.val_interval == 0:
            val_loss, val_metrics = validate(model, val_loader, criterion, device, use_amp=args.use_amp)
            val_dice = val_metrics['dice']
            print(f'  Val Loss: {val_loss:.4f}')
            print(f'  Val Dice: {val_metrics["dice"]:.4f}, Val IoU: {val_metrics["iou"]:.4f}')
            print(f'  Val Precision: {val_metrics["precision"]:.4f}, Val Recall: {val_metrics["recall"]:.4f}')
            print(f'  Val MAE: {val_metrics["mae"]:.4f}')
            
            # 更新最佳 Dice
            if val_dice > best_dice:
                best_dice = val_dice
                print(f'  *** New best Dice: {best_dice:.4f} ***')
        
        # 保存checkpoint
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
            'best_dice': best_dice,
            'train_loss': train_loss,
            'val_dice': val_dice if val_dice is not None else -1.0,
            'imagenet_norm': args.imagenet_norm
        }
        
        # 保存最新模型
        torch.save(checkpoint, os.path.join(args.save_dir, 'latest.pth'))
        
        # 保存最佳模型
        if val_dice is not None and val_dice == best_dice:
            torch.save(checkpoint, os.path.join(args.save_dir, 'best.pth'))
            print(f'  Saved best checkpoint: best.pth (Dice={best_dice:.4f})')
        
        # 每10个epoch保存一次
        if (epoch + 1) % 10 == 0:
            torch.save(checkpoint, os.path.join(args.save_dir, f'epoch_{epoch+1}.pth'))
            print(f'  Saved checkpoint: epoch_{epoch+1}.pth')
    
    print('Training completed!')


if __name__ == '__main__':
    main()

