import os
import zipfile
import struct
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# ==========================================
# 1. ĐỌC VÀ GIẢI MÃ DỮ LIỆU MNIST (IDX)
# ==========================================
def read_idx_images(filepath):
    with open(filepath, "rb") as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        images = np.frombuffer(f.read(), dtype=np.uint8).reshape(num_images, rows, cols)
    return images


def read_idx_labels(filepath):
    with open(filepath, "rb") as f:
        magic, num_labels = struct.unpack(">II", f.read(8))
        labels = np.frombuffer(f.read(), dtype=np.uint8)
    return labels


def find_file(root_dir, filename):
    for root, _, files in os.walk(root_dir):
        if filename in files:
            return os.path.join(root, filename)
    raise FileNotFoundError(f"Không tìm thấy tệp '{filename}' trong thư mục '{root_dir}'")


def load_mnist_data(zip_path="dataset.zip", extract_dir="mnist_data"):
    if not os.path.exists(extract_dir) or len(os.listdir(extract_dir)) == 0:
        if not os.path.exists(zip_path):
            raise FileNotFoundError(f"Không tìm thấy tệp '{zip_path}'. Hãy đặt file cùng thư mục với code.")
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    train_img_path = find_file(extract_dir, "train-images-idx3-ubyte")
    train_lbl_path = find_file(extract_dir, "train-labels-idx1-ubyte")
    test_img_path = find_file(extract_dir, "t10k-images-idx3-ubyte")
    test_lbl_path = find_file(extract_dir, "t10k-labels-idx1-ubyte")

    X_train = read_idx_images(train_img_path)
    y_train = read_idx_labels(train_lbl_path)
    X_test = read_idx_images(test_img_path)
    y_test = read_idx_labels(test_lbl_path)
    return X_train, y_train, X_test, y_test


class MNISTDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img = self.images[idx]
        label = int(self.labels[idx])
        if self.transform:
            img = self.transform(img)
        return img, label


# ==========================================
# 2. KIẾN TRÚC RESNET-18 CHO MNIST (28x28)
# ==========================================
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class MNISTResNet18(nn.Module):
    """
    Kiến trúc ResNet-18 (18 lớp có trọng số):
    - Conv1: 1 lớp (3x3, 64 kênh, stride=1)
    - Layer1..4: 4 giai đoạn x 2 ResidualBlock x 2 Conv = 16 lớp
    - FC: 1 lớp Linear(512 -> 10)
    """
    def __init__(self, num_classes=10):
        super().__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)   # 28x28
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)  # 14x14
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)  # 7x7
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)  # 4x4

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out


# ==========================================
# 3. VẼ BIỂU ĐỒ QUÁ TRÌNH HUẤN LUYỆN
# ==========================================
def plot_training_curves(history, save_path="training_curves.png"):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Biểu đồ Loss
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], "r-s", label="Validation Loss", linewidth=2)
    ax1.set_title("Biểu đồ Hàm mất mát (Loss) - ResNet-18", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend()

    # Biểu đồ Accuracy
    ax2.plot(epochs, history["train_acc"], "b-o", label="Train Accuracy (%)", linewidth=2)
    ax2.plot(epochs, history["val_acc"], "g-s", label="Validation Accuracy (%)", linewidth=2)
    ax2.set_title("Biểu đồ Độ chính xác (Accuracy) - ResNet-18", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Đã lưu biểu đồ quá trình huấn luyện tại: {save_path}")


# ==========================================
# 4. QUY TRÌNH HUẤN LUYỆN CHÍNH
# ==========================================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị huấn luyện: {device}")

    X_train_full, y_train_full, X_test, y_test = load_mnist_data(
        zip_path="dataset.zip",
        extract_dir="mnist_data"
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full,
        test_size=0.1,
        random_state=42,
        stratify=y_train_full
    )
    print(f"Số lượng mẫu -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    train_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomAffine(degrees=10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    eval_transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_loader = DataLoader(MNISTDataset(X_train, y_train, train_transform), batch_size=128, shuffle=True)
    val_loader = DataLoader(MNISTDataset(X_val, y_val, eval_transform), batch_size=256, shuffle=False)
    test_loader = DataLoader(MNISTDataset(X_test, y_test, eval_transform), batch_size=256, shuffle=False)

    model = MNISTResNet18(num_classes=10).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Tổng số tham số mô hình ResNet-18: {total_params:,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12)

    epochs = 12
    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # Đánh giá trên tập Validation
        model.eval()
        val_loss_sum, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss_sum += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()

        val_loss = val_loss_sum / val_total
        val_acc = 100.0 * val_correct / val_total
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | "
              f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "resnet18_mnist.pth")

    np.savez("training_history.npz", **history)
    plot_training_curves(history, save_path="training_curves.png")

    # Đánh giá nhanh trên tập Test
    model.load_state_dict(torch.load("resnet18_mnist.pth", map_location=device))
    model.eval()
    test_correct, test_total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            test_total += labels.size(0)
            test_correct += (preds == labels).sum().item()

    print(f"\nHoàn tất huấn luyện! Best Val Acc: {best_val_acc:.2f}% | Test Acc: {100.0 * test_correct / test_total:.2f}%")
    print("Trọng số mô hình đã lưu tại: resnet18_mnist.pth")


if __name__ == "__main__":
    train()