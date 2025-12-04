import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import time
from tqdm import tqdm
from conformer import ConformerBlock as net
import os

os.environ["CUDA_VISIBLE_DEVICES"] = str(0)
cuda = torch.cuda.is_available()
device = torch.device("cuda" if cuda else "cpu")


def frequency_masking(spec, freq_mask_param, num_mask=1):
    """
    频率掩码：对频谱的频率轴进行随机掩码
    Args:
        spec: 输入频谱，shape=(B, C, F, T)
        freq_mask_param: 最大掩码长度（F）
        num_masks: 掩码数量（mF）
    Returns:
        掩码后的频谱
    """
    b, c, f_dim, t_dim = spec.shape
    for _ in range(num_mask):
        # 进行num_masks次掩码操作
        # 随机选择掩码起始位置和长度
        # np.random.unifom 从均匀分布(low, high)中随机抽取数值，其中区间内的每个值被选中的概率相等。
        f = np.random.uniform(low=0.0, high=freq_mask_param)
        f = int(f)
        f0 = np.random.randint(0, f_dim - f)
        spec[:, :, f0 + f0 + f, :] = 0
    return spec


def time_masking(spec, time_mask_param, num_masks=1):
    b, c, f_dim, t_dim = spec.shape
    for _ in range(num_masks):
        t = np.random.unifom(low=0.0, high=time_mask_param)
        t = int(t)
        t0 = np.random.randint(0, t_dim - t)
        spec[:, :, :, t0 : t0 + t] = 0
    return spec


class SpecAugment(nn.Module):
    def __init__(
        self,
        training=True,
        freq_mask_param=27,
        time_mask_param=100,
        num_freq_masks=1,
        num_time_masks=1,
    ):
        super(SpecAugment, self).__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks
        self.training = training

    def forward(self, spec):
        if self.training:  # 仅训练阶段应用增强
            spec = frequency_masking(spec, self.freq_mask_param, self.num_freq_masks)
            spec = time_masking(spec, self.time_mask_param, self.num_time_masks)
        return spec


def load_training(tra_feats, tra_lab, batch_size):
    # transform = transforms.Compose(
    #     [transforms.Resize([256, 256]),
    #      transforms.RandomCrop(224),
    #      transforms.RandomHorizontalFlip(),
    #      transforms.ToTensor()])
    # data = datasets.ImageFolder(root=root_path + dir, transform=transform)
    # train_loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, drop_last=True, **kwargs)
    tra_feats = np.transpose(tra_feats, (0, 3, 1, 2))
    tra_data = torch.tensor(tra_feats, dtype=torch.float32)
    tra_lab = torch.LongTensor(tra_lab.astype(int))
    tra_dataset = torch.utils.data.TensorDataset(tra_data, tra_lab)
    train_loader = torch.utils.data.DataLoader(
        tra_dataset, batch_size=batch_size, shuffle=True
    )

    return train_loader


def load_testing(te_feats, te_lab, batch_size):
    # transform = transforms.Compose(
    #     [transforms.Resize([224, 224]),
    #      transforms.ToTensor()])
    # data = datasets.ImageFolder(root=root_path + dir, transform=transform)
    # test_loader = torch.utils.data.DataLoader(data, batch_size=batch_size, shuffle=True, **kwargs)
    te_feats = np.transpose(te_feats, (0, 3, 1, 2))
    te_data = torch.tensor(te_feats, dtype=torch.float32)
    te_lab = torch.LongTensor(te_lab.astype(int))
    te_dataset = torch.utils.data.TensorDataset(te_data, te_lab)
    test_loader = torch.utils.data.DataLoader(
        te_dataset, batch_size=batch_size, shuffle=False
    )

    return test_loader


model = net(4, 128, 4, 1024, 3, 0.1).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)


num_epochs = 50
best_acc = 0.0
train_losses = []
train_accs = []
test_losses = []
test_accs = []


def train_one_epoch(model, loader, criterion, optimizer, epoch):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
    for batch_idx, (data, labels) in enumerate(pbar):
        data, labels = data.to(device), labels.to(device)

        # 前向传播
        outputs = model(data)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # 更新进度条
        pbar.set_postfix(
            {
                "loss": f"{total_loss/(batch_idx+1):.4f}",
                "acc": f"{100.*correct/total:.2f}%",
            }
        )

    avg_loss = total_loss / len(loader)
    avg_acc = 100.0 * correct / total
    return avg_loss, avg_acc


# 测试函数
def test(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(loader, desc="[Test]")
        for data, labels in pbar:
            data, labels = data.to(device), labels.to(device)

            outputs = model(data)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix(
                {
                    "loss": f"{total_loss/len(loader):.4f}",
                    "acc": f"{100.*correct/total:.2f}%",
                }
            )

    avg_loss = total_loss / len(loader)
    avg_acc = 100.0 * correct / total
    return avg_loss, avg_acc, np.array(all_preds), np.array(all_labels)


if __name__ == "__main__":
    features = np.load(
        "/data/lijiawei/speech_datasets/features_mat/_iemocap2280/iemocap2280_mel_128_cl1.npz"
    )
    data = features["wav_dir"]
    sub_lab = features["sub_lab"].astype(int)
    kfold_idx = []
    sub_num = max(sub_lab[0]) + 1
    for sub_idx in range(sub_num):
        te_idx, tra_idx = np.where(sub_lab == sub_idx), np.where(sub_lab != sub_idx)
        kfold_idx.append([tra_idx[0].tolist(), te_idx[0].tolist()])
    pred_label_kfold = []
    true_label_kfold = []

    for fold_id in range(sub_num):
        tra_idx, te_idx = kfold_idx[fold_id][0], kfold_idx[fold_id][1]
        tra_feats, te_feats = features["feat"][tra_idx], features["feat"][te_idx]
        # tra_emo_lab, te_emo_lab = features['emo_lab'][0][tra_idx], features['emo_lab'][0][te_idx]
        tra_emo_lab, te_emo_lab = (
            features["emo_lab"][tra_idx],
            features["emo_lab"][te_idx],
        )
        train_loader = load_training(tra_feats, tra_emo_lab, 64)
        test_loader = load_testing(te_feats, te_emo_lab, 64)
        print("开始训练...")
        start_time = time.time()

        for epoch in range(num_epochs):
            # 训练
            train_loss, train_acc = train_one_epoch(
                model, train_loader, criterion, optimizer, epoch
            )
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # 测试
            test_loss, test_acc, preds, labels = test(model, test_loader, criterion)
            pred_label_kfold.extend(preds)
            true_label_kfold.extend(labels)
            test_losses.append(test_loss)
            test_accs.append(test_acc)

            # 学习率调整
            scheduler.step(test_loss)

            # 保存最佳模型
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_acc": best_acc,
                    },
                    "best_model.pth",
                )

            # 打印 epoch 结果
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(
                f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}% (Best: {best_acc:.2f}%)"
            )
            print("-" * 50)

            # 训练时间统计
            total_time = time.time() - start_time
            print(f"\n训练完成! 总时间: {total_time/60:.2f} 分钟")
            print(f"最佳测试准确率: {best_acc:.2f}%")

            # -------------------------- 可视化部分 --------------------------
            # 1. 损失和准确率曲线
            # plt.figure(figsize=(12, 5))

            # # 损失曲线
            # plt.subplot(1, 2, 1)
            # plt.plot(train_losses, label="Train Loss")
            # plt.plot(test_losses, label="Test Loss")
            # plt.title("Loss Curve")
            # plt.xlabel("Epoch")
            # plt.ylabel("Loss")
            # plt.legend()
            # plt.grid(True)

            # # 准确率曲线
            # plt.subplot(1, 2, 2)
            # plt.plot(train_accs, label="Train Acc")
            # plt.plot(test_accs, label="Test Acc")
            # plt.title("Accuracy Curve")
            # plt.xlabel("Epoch")
            # plt.ylabel("Accuracy (%)")
            # plt.legend()
            # plt.grid(True)

            # plt.tight_layout()
            # plt.savefig("loss_acc_curve.png", dpi=300, bbox_inches="tight")
            # plt.show()

            # 2. 混淆矩阵
            # 获取测试集的预测结果
            _, _, preds, labels = test(model, test_loader, criterion)

            # 绘制混淆矩阵
            plt.figure(figsize=(8, 6))
            cm = confusion_matrix(labels, preds)
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=[f"Class {i}" for i in range(4)],
                yticklabels=[f"Class {i}" for i in range(4)],
            )
            plt.title("Confusion Matrix")
            plt.xlabel("Predicted Label")
            plt.ylabel("True Label")
            plt.tight_layout()
            plt.savefig(
                "fold" + str(fold_id) + "_confusion_matrix.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.show()

            # 3. 分类报告
            print("\n分类报告:")
            print(
                classification_report(
                    labels, preds, target_names=[f"Class {i}" for i in range(4)]
                )
            )

            # 加载最佳模型（可选）
            checkpoint = torch.load("best_model.pth")
            model.load_state_dict(checkpoint["model_state_dict"])
            print(
                f'\n已加载最佳模型 (Epoch {checkpoint["epoch"]+1}, Acc {checkpoint["best_acc"]:.2f}%)'
            )
    classification_report(true_label_kfold, pred_label_kfold, digits=4)
