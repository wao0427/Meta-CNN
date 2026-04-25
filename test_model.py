"""
简单测试脚本，验证模型结构是否正确
"""

import argparse

import torch

from models import MateCNNet, SimpleResNetEncoder, Res2NetEncoder


def parse_args():
    parser = argparse.ArgumentParser(description="Quick sanity check for Mate-CNN")
    parser.add_argument('--backbone', type=str, default='res2net50',
                        choices=['resnet34', 'resnet50', 'res2net50'])
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--num_heads', type=int, default=4)
    parser.add_argument('--num_prototypes', type=int, default=16)
    parser.add_argument('--res2net_base_width', type=int, default=26)
    parser.add_argument('--res2net_scale', type=int, default=4)
    parser.add_argument('--res2net_weights', type=str,
                        default='/home/yantao/work2025/Meta-CNN/res2net50_v1b_26w_4s-3cf99910.pth')
    return parser.parse_args()


def build_encoder(backbone, res2net_base_width, res2net_scale, res2net_weights):
    if backbone in ['resnet34', 'resnet50']:
        encoder = SimpleResNetEncoder(backbone=backbone, pretrained=False)
        in_channels = (64, 64, 128, 256) if backbone == 'resnet34' else (64, 256, 512, 1024)  # [1/2, 1/4, 1/8, 1/16]
    else:
        encoder = Res2NetEncoder(
            base_width=res2net_base_width,
            scale=res2net_scale,
            weights_path=res2net_weights,
        )
        in_channels = (64, 256, 512, 1024)  # [1/2, 1/4, 1/8, 1/16]
    return encoder, in_channels


def test_model():
    args = parse_args()
    print(f"Testing Mate-CNN model with backbone={args.backbone} ...")

    encoder, in_channels = build_encoder(
        args.backbone,
        args.res2net_base_width,
        args.res2net_scale,
        args.res2net_weights
    )

    model = MateCNNet(
        encoder,
        in_channels_list=in_channels,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_prototypes=args.num_prototypes
    )

    # 测试前向传播
    x = torch.randn(2, 3, 352, 352)
    print(f"Input shape: {x.shape}")

    seg_logit, boundary_logit = model(x)

    print(f"Segmentation output shape: {seg_logit.shape}")
    print(f"Boundary output shape: {boundary_logit.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print("\nModel test passed!")


if __name__ == '__main__':
    test_model()

