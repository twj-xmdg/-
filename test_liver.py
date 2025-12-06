import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from skimage import measure
import warnings
from torch.utils.data import Subset, DataLoader
from sklearn.model_selection import train_test_split

# 导入训练文件中的类和函数
from train_liver import (
    SimpleLiverDataset,
    create_simple_transform,
    UNet,
    spatial_size,
    data_root,
    device
)

warnings.filterwarnings('ignore')
plt.rcParams["font.family"] = ["SimHei"]
plt.rcParams["font.size"] = 10


def load_best_model(model_path):
    """加载训练好的最佳肝脏分割模型（完全匹配训练配置）"""
    # 严格按照训练文件中的模型配置创建
    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,  # 背景和肝脏（2类）
        channels=(16, 32, 64, 128),  # 完全匹配训练配置
        strides=(2, 2, 2),
        num_res_units=2,
        norm="batch"
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # 训练文件中保存的是字典格式，包含model_state_dict键
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        best_dice = checkpoint.get('best_dice', 0.0)
        print(f"加载模型成功！最佳Dice: {best_dice:.4f}")
    else:
        # 备用方案：直接加载
        model.load_state_dict(checkpoint)
        print("加载模型成功！")

    model.eval()
    return model


def visualize_patient_slices(model, patient_data, device, save_dir="liver_test_visualization"):
    """可视化单个患者的肝脏分割切片"""
    os.makedirs(save_dir, exist_ok=True)

    # 获取数据并预测（完全匹配训练文件的处理方式）
    with torch.no_grad():
        image = patient_data["image"].to(device)
        label = patient_data["label"].to(device)
        outputs = model(image)
        preds = torch.argmax(outputs, dim=1)
        pred_binary = (preds == 1).float()

    # 转成numpy并确保数据类型一致
    image_np = image[0, 0].cpu().numpy()
    label_np = (label[0, 0] > 0).cpu().numpy().astype(np.float32)  # 统一为float32
    pred_np = pred_binary[0].cpu().numpy().astype(np.float32)      # 统一为float32

    # 计算该患者的Dice值（使用乘法代替按位与）
    intersection = (pred_np * label_np).sum()
    dice = (2 * intersection) / (pred_np.sum() + label_np.sum() + 1e-6)

    # 计算每个切片的Dice系数（找到分割最好的切片）
    slice_dice_scores = []
    valid_slices = []

    for slice_idx in range(label_np.shape[2]):
        label_slice = label_np[:, :, slice_idx]
        pred_slice = pred_np[:, :, slice_idx]

        if label_slice.sum() > 0:  # 只考虑有肝脏的切片
            # 使用乘法代替按位与，避免类型错误
            slice_intersection = (pred_slice * label_slice).sum()
            slice_dice = (2 * slice_intersection) / (pred_slice.sum() + label_slice.sum() + 1e-6)
            slice_dice_scores.append((slice_idx, slice_dice))
            valid_slices.append(slice_idx)

    # 智能选择3张多样化的切片
    selected_slices = []

    if slice_dice_scores:
        # 1. 分割最好的切片（Dice最高）- 必须包含
        best_slice = max(slice_dice_scores, key=lambda x: x[1])[0]
        selected_slices.append(best_slice)

        # 2. 肝脏面积最大的切片
        slice_liver_area = [label_np[:, :, i].sum() for i in valid_slices]
        max_liver_slice = valid_slices[np.argmax(slice_liver_area)]
        if max_liver_slice != best_slice:
            selected_slices.append(max_liver_slice)
        else:
            # 如果和最佳切片相同，选第二大的
            sorted_liver = sorted(zip(valid_slices, slice_liver_area), key=lambda x: x[1], reverse=True)
            if len(sorted_liver) > 1:
                selected_slices.append(sorted_liver[1][0])

        # 3. 均匀分布的切片（从不同区域选择）
        if len(valid_slices) > 3:
            # 将切片分为前、中、后三部分
            third = len(valid_slices) // 3
            regions = [valid_slices[:third], valid_slices[third:2 * third], valid_slices[2 * third:]]

            for region in regions:
                if len(region) > 0:
                    # 选区域中间的切片
                    region_slice = region[len(region) // 2]
                    if region_slice not in selected_slices:
                        selected_slices.append(region_slice)
                        break

        # 确保有3个不同的切片
        while len(selected_slices) < 3 and len(valid_slices) > len(selected_slices):
            for s in valid_slices:
                if s not in selected_slices:
                    selected_slices.append(s)
                    break
    else:
        # 如果没有有效切片，选均匀分布的切片
        selected_slices = [spatial_size[2] // 4, spatial_size[2] // 2, 3 * spatial_size[2] // 4]

    # 确保切片数量为3并排序
    selected_slices = list(set(selected_slices[:3]))
    selected_slices.sort()

    # 获取患者ID（从数据中提取）
    patient_id = f"patient_{len(os.listdir(save_dir)) // 2 + 1}"

    # 绘图（3行3列布局）
    fig, axes = plt.subplots(3, 3, figsize=(18, 18))
    fig.suptitle(f"肝脏分割结果 | 患者 {patient_id} | Dice系数: {dice:.4f}", fontsize=14, fontweight="bold")

    for i, slice_idx in enumerate(selected_slices):
        # 计算当前切片的Dice
        label_slice = label_np[:, :, slice_idx]
        pred_slice = pred_np[:, :, slice_idx]
        slice_intersection = (pred_slice * label_slice).sum()  # 使用乘法
        slice_dice = (2 * slice_intersection) / (
                    pred_slice.sum() + label_slice.sum() + 1e-6) if label_slice.sum() > 0 else 0

        # 第一列：原图
        axes[i, 0].imshow(image_np[:, :, slice_idx], cmap="gray")
        axes[i, 0].set_title(f"切片 {slice_idx} - CT原图")
        axes[i, 0].axis("off")

        # 第二列：原图+真实肝脏
        axes[i, 1].imshow(image_np[:, :, slice_idx], cmap="gray")
        axes[i, 1].imshow(label_slice, cmap="Reds", alpha=0.5)
        axes[i, 1].set_title(f"切片 {slice_idx} - 真实肝脏")
        axes[i, 1].axis("off")

        # 第三列：原图+预测肝脏（标注Dice）
        axes[i, 2].imshow(image_np[:, :, slice_idx], cmap="gray")
        axes[i, 2].imshow(pred_slice, cmap="Greens", alpha=0.5)
        title_text = f"切片 {slice_idx} - 预测肝脏"
        if slice_idx == best_slice:
            title_text += f" (最佳Dice: {slice_dice:.3f})"
        axes[i, 2].set_title(title_text)
        axes[i, 2].axis("off")

    # 添加图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='red', alpha=0.5, label='真实肝脏'),
        Patch(facecolor='green', alpha=0.5, label='预测肝脏')
    ]
    fig.legend(handles=legend_elements, loc="lower center", ncol=2, fontsize=12)

    plt.tight_layout(rect=[0, 0.05, 1, 0.95])
    save_path = os.path.join(save_dir, f"liver_{patient_id}_slices.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存肝脏切片可视化: {save_path}")


def visualize_3d_liver(model, patient_data, device, save_dir="liver_test_visualization"):
    """可视化患者的3D肝脏结构"""
    os.makedirs(save_dir, exist_ok=True)

    # 获取数据并预测
    with torch.no_grad():
        image = patient_data["image"].to(device)
        label = patient_data["label"].to(device)
        outputs = model(image)
        preds = torch.argmax(outputs, dim=1)
        pred_binary = (preds == 1).float()

    # 转成numpy并确保数据类型一致
    label_np = (label[0, 0] > 0).cpu().numpy().astype(np.float32)
    pred_np = pred_binary[0].cpu().numpy().astype(np.float32)

    # 获取患者ID
    patient_id = f"patient_{len(os.listdir(save_dir)) // 2 + 1}"

    try:
        # 提取3D表面（Marching Cubes算法）
        verts_true, faces_true, _, _ = measure.marching_cubes(label_np, level=0.5)
        verts_pred, faces_pred, _, _ = measure.marching_cubes(pred_np, level=0.5)

        # 绘图
        fig = plt.figure(figsize=(12, 6))

        # 左图：真实肝脏（红色）
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.plot_trisurf(verts_true[:, 0], verts_true[:, 1], verts_true[:, 2],
                         triangles=faces_true, color='red', alpha=0.7)
        ax1.set_title(f"患者 {patient_id} | 真实肝脏3D结构", fontsize=12)
        ax1.axis("off")

        # 右图：预测肝脏（绿色）
        ax2 = fig.add_subplot(122, projection='3d')
        ax2.plot_trisurf(verts_pred[:, 0], verts_pred[:, 1], verts_pred[:, 2],
                         triangles=faces_pred, color='green', alpha=0.7)
        ax2.set_title(f"患者 {patient_id} | 预测肝脏3D结构", fontsize=12)
        ax2.axis("off")

        plt.tight_layout()
        save_path = os.path.join(save_dir, f"liver_{patient_id}_3d.png")
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"已保存肝脏3D可视化: {save_path}")
    except Exception as e:
        print(f"患者 {patient_id} 的3D可视化失败: {e}")


def main():
    print("=== 肝脏分割模型测试与可视化 ===")

    # 1. 加载模型（使用训练文件中完全相同的配置）
    model = load_best_model("best_liver_model.pth")

    # 2. 创建验证集（和训练时完全一致）
    transform = create_simple_transform(spatial_size)
    full_dataset = SimpleLiverDataset(data_root, transform=transform)

    _, val_indices = train_test_split(
        list(range(len(full_dataset))), test_size=0.3, random_state=42
    )

    val_dataset = Subset(full_dataset, val_indices)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"验证集包含 {len(val_dataset)} 个患者")

    # 3. 对每个患者可视化切片和3D图
    for idx, patient_data in enumerate(val_loader):
        visualize_patient_slices(model, patient_data, device)
        visualize_3d_liver(model, patient_data, device)

    print("=== 测试完成！结果保存在 liver_test_visualization 文件夹 ===")


if __name__ == "__main__":
    main()