import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns

from train_resnet import MNISTResNet18, MNISTDataset, load_mnist_data


def evaluate_all():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Đang đánh giá mô hình ResNet-18 trên thiết bị: {device}\n")

    # 1. Nạp tập dữ liệu Test (10.000 mẫu)
    _, _, X_test, y_test = load_mnist_data(zip_path="dataset.zip", extract_dir="mnist_data")

    eval_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    test_loader = DataLoader(MNISTDataset(X_test, y_test, eval_transform), batch_size=256, shuffle=False)

    # 2. Nạp trọng số ResNet-18
    model = MNISTResNet18(num_classes=10).to(device)
    model.load_state_dict(torch.load("resnet18_mnist.pth", map_location=device))
    model.eval()

    # 3. Thu thập dự đoán và xác suất Softmax
    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)
            _, preds = torch.max(probs, 1)

            all_probs.append(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.vstack(all_probs)
    y_true_bin = label_binarize(y_true, classes=list(range(10)))

    # 4. Tính toán toàn bộ các độ đo tổng hợp
    acc = accuracy_score(y_true, y_pred) * 100
    prec_macro = precision_score(y_true, y_pred, average="macro") * 100
    rec_macro = recall_score(y_true, y_pred, average="macro") * 100
    f1_macro = f1_score(y_true, y_pred, average="macro") * 100
    roc_auc_macro = roc_auc_score(y_true_bin, y_prob, average="macro", multi_class="ovr") * 100
    total_errors = int(np.sum(y_true != y_pred))

    print("=" * 68)
    print("BẢNG TỔNG HỢP CÁC ĐỘ ĐO ĐÁNH GIÁ RESNET-18 TRÊN TẬP MNIST TEST")
    print("=" * 68)
    print(f"• Tổng số mẫu kiểm thử              : {len(y_true):,} mẫu")
    print(f"• Số mẫu nhận dạng đúng / sai       : {len(y_true) - total_errors:,} đúng / {total_errors} sai")
    print(f"• Accuracy  (Độ chính xác tổng thể) : {acc:.2f}%")
    print(f"• Precision (Độ chính xác Macro)    : {prec_macro:.2f}%")
    print(f"• Recall    (Độ phủ Macro)          : {rec_macro:.2f}%")
    print(f"• F1-Score  (Trung bình điều hòa)   : {f1_macro:.2f}%")
    print(f"• ROC-AUC   (Diện tích dưới ROC)    : {roc_auc_macro:.4f}%")
    print("=" * 68)

    print("\nBÁO CÁO CHI TIẾT THEO TỪNG CHỮ SỐ (0 - 9):")
    target_names = [f"Số {i}" for i in range(10)]
    print(classification_report(y_true, y_pred, target_names=target_names, digits=4))

    # ==========================================
    # BIỂU ĐỒ 1: MA TRẬN NHẦM LẪN (CONFUSION MATRIX)
    # ==========================================
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=range(10), yticklabels=range(10), cbar_kws={"label": "Số lượng mẫu"}
    )
    plt.title("Ma trận nhầm lẫn (Confusion Matrix) - ResNet-18 trên MNIST Test", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Nhãn dự đoán (Predicted Label)", fontsize=11)
    plt.ylabel("Nhãn thực tế (True Label)", fontsize=11)
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=300)
    plt.close()

    # ==========================================
    # BIỂU ĐỒ 2: PRECISION, RECALL, F1-SCORE TỪNG LỚP
    # ==========================================
    prec_per_class = precision_score(y_true, y_pred, average=None) * 100
    rec_per_class = recall_score(y_true, y_pred, average=None) * 100
    f1_per_class = f1_score(y_true, y_pred, average=None) * 100

    x = np.arange(10)
    width = 0.26
    plt.figure(figsize=(12, 5.5))
    plt.bar(x - width, prec_per_class, width, label="Precision (%)", color="#2563eb")
    plt.bar(x, rec_per_class, width, label="Recall (%)", color="#10b981")
    plt.bar(x + width, f1_per_class, width, label="F1-Score (%)", color="#f59e0b")

    plt.ylim(98.0, 100.2)
    plt.xticks(x, [f"Số {i}" for i in range(10)])
    plt.ylabel("Tỷ lệ (%)")
    plt.title("So sánh Precision, Recall và F1-Score theo từng chữ số (ResNet-18)", fontsize=13, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig("metrics_per_class.png", dpi=300)
    plt.close()

    # ==========================================
    # BIỂU ĐỒ 3: ĐƯỜNG CONG ROC-AUC ĐA LỚP
    # ==========================================
    plt.figure(figsize=(9, 7))
    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for i, color in zip(range(10), colors):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color=color, lw=2, label=f"Số {i} (AUC = {roc_auc:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1.2, label="Ngẫu nhiên (AUC = 0.5000)")
    plt.xlim([-0.005, 0.05])  # Phóng to góc trên bên trái để thấy rõ đường cong sát 1.0
    plt.ylim([0.95, 1.002])
    plt.xlabel("False Positive Rate (FPR)")
    plt.ylabel("True Positive Rate (TPR)")
    plt.title("Đường cong ROC (Zoom góc trên trái) - ResNet-18", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig("roc_curves.png", dpi=300)
    plt.close()

    # ==========================================
    # BIỂU ĐỒ 4: CÁC MẪU BỊ NHẬN DẠNG NHẦM (ERROR ANALYSIS)
    # ==========================================
    wrong_indices = np.where(y_true != y_pred)[0]
    num_show = min(15, len(wrong_indices))
    if num_show > 0:
        cols = 5
        rows = (num_show + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(12, 2.8 * rows))
        axes = axes.flatten()
        for idx in range(rows * cols):
            axes[idx].axis("off")
            if idx < num_show:
                sample_idx = wrong_indices[idx]
                axes[idx].imshow(X_test[sample_idx], cmap="gray")
                conf = y_prob[sample_idx][y_pred[sample_idx]] * 100
                axes[idx].set_title(
                    f"Thực tế: {y_true[sample_idx]} | Đoán: {y_pred[sample_idx]}\n(Tin cậy: {conf:.1f}%)",
                    fontsize=9.5, color="#dc2626"
                )
        plt.suptitle(f"Phân tích {num_show} mẫu nhận dạng nhầm tiêu biểu trên tập Test (Tổng sai: {total_errors}/10.000)",
                     fontsize=12, fontweight="bold")
        plt.tight_layout()
        plt.savefig("misclassified_samples.png", dpi=300)
        plt.close()

    print("\nĐã xuất thành công 4 biểu đồ phục vụ báo cáo:")
    print("  1. confusion_matrix.png      (Ma trận nhầm lẫn)")
    print("  2. metrics_per_class.png     (Biểu đồ cột Precision / Recall / F1 từng số)")
    print("  3. roc_curves.png            (Đường cong ROC-AUC 10 lớp)")
    print("  4. misclassified_samples.png (Trực quan hóa các mẫu dự đoán sai)")


if __name__ == "__main__":
    evaluate_all()