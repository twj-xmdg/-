import os
import numpy as np
import nibabel as nib
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from monai.networks.nets import UNet
from monai.losses import DiceCELoss
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd,
    ScaleIntensityRanged, CropForegroundd, Lambdad,
    Resized, ToTensord
)
from torch.optim.lr_scheduler import ReduceLROnPlateau
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')
# 设置中文字体显示
plt.rcParams["font.family"] = ["SimHei"]

# ====================== 配置参数 ======================
data_root = "3Dircadb1"  # 数据集路径
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

batch_size = 1
epochs = 100
learning_rate = 1e-4
spatial_size = (128, 128, 96)


# ====================== 修复的损失函数 ======================
class FixedDiceCELoss(nn.Module):
    def __init__(self):
        super(FixedDiceCELoss, self).__init__()
        self.dice_ce = DiceCELoss(
            to_onehot_y=True,
            softmax=True,
            lambda_dice=1.0,
            lambda_ce=1.0
        )

    def forward(self, inputs, targets):
        # 确保targets有正确的维度 [B, 1, H, W, D]
        if targets.dim() == 4:
            targets = targets.unsqueeze(1)  # [B, H, W, D] -> [B, 1, H, W, D]
        elif targets.dim() == 5 and targets.shape[1] == 1:
            # 已经是正确格式
            pass
        else:
            # 取第一个通道
            targets = targets[:, 0:1]

        return self.dice_ce(inputs, targets)


# ====================== 简化的数据集类 ======================
class SimpleLiverDataset(Dataset):
    def __init__(self, data_root, transform=None):
        self.data_root = data_root
        self.transform = transform
        self.samples = self._prepare_samples()

    def _prepare_samples(self):
        samples = []
        patient_folders = [f for f in os.listdir(self.data_root)
                           if f.startswith("3Dircadb1.") and os.path.isdir(os.path.join(self.data_root, f))]

        print("正在扫描数据集...")
        for patient in patient_folders:
            patient_path = os.path.join(self.data_root, patient)

            # CT图像路径
            image_path = os.path.join(patient_path, "PATIENT_DICOM")
            # 肝脏标签路径
            liver_path = os.path.join(patient_path, "MASKS_DICOM", "liver")

            # 检查必要文件是否存在
            if not os.path.exists(image_path):
                print(f"跳过 {patient}: 缺少CT图像")
                continue
            if not os.path.exists(liver_path):
                print(f"跳过 {patient}: 缺少肝脏标签")
                continue

            sample = {
                "image": image_path,
                "label": liver_path  # 直接使用label键
            }
            samples.append(sample)

        print(f"总共找到 {len(samples)} 个有效样本")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 直接使用路径，让MONAI处理加载
        data_dict = {
            "image": sample["image"],
            "label": sample["label"]
        }

        if self.transform:
            data_dict = self.transform(data_dict)

        return data_dict


# ====================== 数据变换 ======================
def create_simple_transform(spatial_size):
    """创建简单的数据变换"""
    return Compose([
        # 加载图像和标签
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),

        # 强度归一化
        ScaleIntensityRanged(keys=["image"], a_min=-100, a_max=240, b_min=0.0, b_max=1.0),

        # 标签二值化！重要修复！
        Lambdad(keys=["label"], func=lambda x: (x > 0).float()),

        # 裁剪前景
        CropForegroundd(keys=["image", "label"], source_key="label", margin=10),

        # 重采样到统一尺寸
        Resized(keys=["image", "label"], spatial_size=spatial_size, mode=("trilinear", "nearest")),

        # 转换为张量
        ToTensord(keys=["image", "label"])
    ])


# ====================== 详细评估函数 ======================
def detailed_evaluation(model, loader, device):
    """详细的评估函数"""
    model.eval()
    dice_scores = []
    iou_scores = []
    precision_scores = []
    recall_scores = []
    f1_scores = []

    with torch.no_grad():
        for batch_data in loader:
            images = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)

            # 二值化标签
            labels_binary = (labels > 0).float()

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            pred_binary = (preds == 1).float()

            if labels_binary.sum() > 0:
                # 计算Dice
                intersection = (pred_binary * labels_binary).sum()
                dice = (2. * intersection) / (pred_binary.sum() + labels_binary.sum() + 1e-6)
                dice_scores.append(dice.item())

                # 计算IoU
                union = (pred_binary + labels_binary).clamp(0, 1).sum()
                iou = intersection / (union + 1e-6)
                iou_scores.append(iou.item())

                # 计算精确度和召回率
                tp = (pred_binary * labels_binary).sum()
                fp = (pred_binary * (1 - labels_binary)).sum()
                fn = ((1 - pred_binary) * labels_binary).sum()
                tn = ((1 - pred_binary) * (1 - labels_binary)).sum()

                precision = tp / (tp + fp + 1e-6)
                recall = tp / (tp + fn + 1e-6)
                f1 = 2 * (precision * recall) / (precision + recall + 1e-6)

                precision_scores.append(precision.item())
                recall_scores.append(recall.item())
                f1_scores.append(f1.item())

    if dice_scores:
        print(f"详细评估结果:")
        print(f"  Dice系数: {np.mean(dice_scores):.4f} ± {np.std(dice_scores):.4f}")
        print(f"  IoU: {np.mean(iou_scores):.4f} ± {np.std(iou_scores):.4f}")
        print(f"  精确度: {np.mean(precision_scores):.4f} ± {np.std(precision_scores):.4f}")
        print(f"  召回率: {np.mean(recall_scores):.4f} ± {np.std(recall_scores):.4f}")
        print(f"  F1分数: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
        print(f"  样本数量: {len(dice_scores)}")

        # 打印每个样本的Dice分数
        print("各样本Dice分数:", [f"{d:.4f}" for d in dice_scores])

    return np.mean(dice_scores) if dice_scores else 0.0


# ====================== 数据分布检查 ======================
def check_data_distribution(dataset):
    """检查数据分布"""
    print("\n检查数据分布...")
    liver_volumes = []
    label_values = []

    for i in range(min(3, len(dataset))):  # 检查前3个样本
        data = dataset[i]
        labels = data["label"]

        liver_volume = (labels > 0).float().sum().item()
        liver_volumes.append(liver_volume)
        label_values.extend([labels.min().item(), labels.max().item()])

        print(f"样本 {i + 1}:")
        print(f"  图像形状: {labels.shape}")
        print(f"  肝脏体素数: {liver_volume}")
        print(f"  标签值范围: {labels.min().item():.1f} ~ {labels.max().item():.1f}")
        print(f"  肝脏占比: {liver_volume / labels.numel():.4f}")

    if liver_volumes:
        print(f"\n统计信息:")
        print(f"  平均肝脏体积: {np.mean(liver_volumes):.0f} 体素")
        print(f"  最小肝脏体积: {np.min(liver_volumes):.0f} 体素")
        print(f"  最大肝脏体积: {np.max(liver_volumes):.0f} 体素")
        print(f"  标签值范围: {np.min(label_values):.1f} ~ {np.max(label_values):.1f}")


# ====================== 模型和训练 ======================
def main():
    print("=== 肝脏分割训练开始 ===")

    # 创建数据集
    dataset = SimpleLiverDataset(data_root, transform=create_simple_transform(spatial_size))

    if len(dataset) == 0:
        print("错误：没有找到有效数据！")
        return

    print(f"成功加载 {len(dataset)} 个样本")

    # 检查数据分布
    check_data_distribution(dataset)

    # 分割数据集
    train_indices, val_indices = train_test_split(
        list(range(len(dataset))), test_size=0.3, random_state=42
    )

    train_dataset = Subset(dataset, train_indices)
    val_dataset = Subset(dataset, val_indices)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

    print(f"\n数据集分割:")
    print(f"  训练集: {len(train_dataset)} 个样本")
    print(f"  验证集: {len(val_dataset)} 个样本")

    # 创建模型 - 只分割肝脏 (2类: 背景, 肝脏)
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,  # 背景和肝脏
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
        norm="batch"
    ).to(device)

    # 打印模型参数数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数数量: {total_params:,}")

    # 损失函数和优化器
    criterion = FixedDiceCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)

    print("\n开始训练...")
    print("=" * 80)

    best_dice = 0.0
    train_losses = []
    val_dices = []

    for epoch in range(epochs):
        # 训练阶段
        model.train()
        train_loss = 0.0

        for batch_data in train_loader:
            images = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)

            # 二值化标签 (0=背景, 1=肝脏)
            labels_binary = (labels > 0).float()

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels_binary)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # 验证阶段
        if (epoch + 1) % 2 == 0 or epoch < 5:  # 前5个epoch和每2个epoch验证一次
            print(f"\nEpoch [{epoch + 1:03d}/{epochs}] 验证结果:")
            avg_val_dice = detailed_evaluation(model, val_loader, device)
            val_dices.append(avg_val_dice)

            # 更新学习率
            scheduler.step(avg_train_loss)
            current_lr = optimizer.param_groups[0]['lr']

            print(f"训练损失: {avg_train_loss:.4f} | 学习率: {current_lr:.2e}")

            # 保存最佳模型
            if avg_val_dice > best_dice:
                best_dice = avg_val_dice
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_dice': best_dice,
                    'train_losses': train_losses,
                    'val_dices': val_dices
                }, "best_liver_model.pth")
                print(f"★ 保存最佳模型 ★ Dice: {best_dice:.4f}")
        else:
            # 只打印训练损失
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Epoch [{epoch + 1:03d}/{epochs}] | Loss: {avg_train_loss:.4f} | LR: {current_lr:.2e}")

    print("=" * 80)
    print(f"训练完成！最佳Dice系数: {best_dice:.4f}")

    # 绘制训练曲线
    plot_training_curve(train_losses, val_dices)

    # 可视化结果
    visualize_results(model, val_loader, device)


def plot_training_curve(train_losses, val_dices):
    """绘制训练曲线"""
    plt.figure(figsize=(12, 4))

    # 训练损失
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, 'b-', label='Training Loss')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # 验证Dice
    plt.subplot(1, 2, 2)
    plt.plot(val_dices, 'r-', label='Validation Dice')
    plt.title('Validation Dice Score')
    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('training_curve.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("训练曲线已保存为 training_curve.png")


def visualize_results(model, loader, device, save_dir="results"):
    """可视化分割结果"""
    os.makedirs(save_dir, exist_ok=True)
    model.eval()

    print("\n生成可视化结果...")

    with torch.no_grad():
        for idx, batch_data in enumerate(loader):
            if idx >= 6:  # 只显示前6个样本
                break

            images = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)

            # 转换为numpy
            image_np = images[0, 0].cpu().numpy()
            label_np = (labels[0, 0] > 0).cpu().numpy().astype(np.uint8)  # 二值化
            pred_np = (preds[0] == 1).cpu().numpy().astype(np.uint8)  # 二值化

            # 计算这个样本的Dice
            intersection = (pred_np * label_np).sum()
            dice = (2. * intersection) / (pred_np.sum() + label_np.sum() + 1e-6)

            # 找到中心切片
            slice_idx = image_np.shape[2] // 2

            # 创建可视化
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))

            # 原始CT
            axes[0].imshow(image_np[:, :, slice_idx], cmap="gray")
            axes[0].set_title("CT Image")
            axes[0].axis("off")

            # 真实标签
            axes[1].imshow(image_np[:, :, slice_idx], cmap="gray")
            axes[1].imshow(label_np[:, :, slice_idx], alpha=0.5, cmap="jet")
            axes[1].set_title(f"Ground Truth\nLiver voxels: {label_np.sum()}")
            axes[1].axis("off")

            # 预测结果
            axes[2].imshow(image_np[:, :, slice_idx], cmap="gray")
            axes[2].imshow(pred_np[:, :, slice_idx], alpha=0.5, cmap="jet")
            axes[2].set_title(f"Prediction\nDice: {dice:.4f}")
            axes[2].axis("off")

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f"result_{idx}.png"), dpi=150, bbox_inches="tight")
            plt.close()

            print(f"样本 {idx}: Dice = {dice:.4f}")

    print(f"可视化结果已保存至 {save_dir} 文件夹")


if __name__ == "__main__":
    main()




