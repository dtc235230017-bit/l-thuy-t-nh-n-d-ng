import os
import numpy as np
from sklearn.model_selection import train_test_split
from train_resnet import load_mnist_data

# 1. Đọc dữ liệu gốc từ dataset.zip (hoặc thư mục mnist_data)
X_train_full, y_train_full, X_test, y_test = load_mnist_data(
    zip_path="dataset.zip",
    extract_dir="mnist_data"
)

# 2. Chia tập Train gốc (60.000) -> Train (54.000) & Validation (6.000)
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.1,
    random_state=42,
    stratify=y_train_full
)

# 3. Lưu thành 3 file nén chuẩn của NumPy (.npz) trong thư mục 'dataset_splitted'
os.makedirs("dataset_splitted", exist_ok=True)

np.savez_compressed("dataset_splitted/train.npz", images=X_train, labels=y_train)
np.savez_compressed("dataset_splitted/val.npz", images=X_val, labels=y_val)
np.savez_compressed("dataset_splitted/test.npz", images=X_test, labels=y_test)

print("Đã lưu 3 tập dữ liệu thành công vào thư mục 'dataset_splitted/':")
print(f" - train.npz : {X_train.shape[0]} mẫu")
print(f" - val.npz   : {X_val.shape[0]} mẫu")
print(f" - test.npz  : {X_test.shape[0]} mẫu")