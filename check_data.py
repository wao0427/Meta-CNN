"""
检查数据集是否能正常加载
"""

import os
from datasets.polyp_dataset import PolypDataset
from torch.utils.data import DataLoader

def check_dataset():
    train_dir = '/home/yantao/work2025/Meta-CNN/datasets/TrainDB'
    img_dir = os.path.join(train_dir, 'images')
    mask_dir = os.path.join(train_dir, 'masks')
    
    if not os.path.exists(img_dir):
        print(f"Error: Image directory not found: {img_dir}")
        return
    
    if not os.path.exists(mask_dir):
        print(f"Error: Mask directory not found: {mask_dir}")
        return
    
    print(f"Image directory: {img_dir}")
    print(f"Mask directory: {mask_dir}")
    
    # 创建数据集
    dataset = PolypDataset(
        image_dir=img_dir,
        mask_dir=mask_dir,
        img_size=(352, 352),
        augment=False,
        extract_boundary=True
    )
    
    print(f"\nDataset size: {len(dataset)}")
    
    if len(dataset) == 0:
        print("Warning: Dataset is empty!")
        return
    
    # 测试加载一个样本
    print("\nTesting data loading...")
    sample = dataset[0]
    
    print(f"Image shape: {sample['image'].shape}")
    print(f"Mask shape: {sample['mask'].shape}")
    print(f"Boundary shape: {sample['boundary'].shape}")
    print(f"Image name: {sample['name']}")
    print(f"Mask value range: [{sample['mask'].min():.2f}, {sample['mask'].max():.2f}]")
    print(f"Boundary value range: [{sample['boundary'].min():.2f}, {sample['boundary'].max():.2f}]")
    
    # 测试DataLoader
    print("\nTesting DataLoader...")
    dataloader = DataLoader(dataset, batch_size=2, shuffle=False, num_workers=0)
    
    for i, batch in enumerate(dataloader):
        print(f"Batch {i+1}:")
        print(f"  Images: {batch['image'].shape}")
        print(f"  Masks: {batch['mask'].shape}")
        print(f"  Boundaries: {batch['boundary'].shape}")
        if i >= 2:  # 只测试前3个batch
            break
    
    print("\nData check passed!")

if __name__ == '__main__':
    check_dataset()

