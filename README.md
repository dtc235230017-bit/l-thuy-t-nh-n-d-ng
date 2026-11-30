# Dự án Nhận dạng Chữ số Viết tay (MNIST - ResNet)

## 1. Cấu trúc thư mục
```text
MNIST_ResNet/
├── datase.zip            # Đặt file dữ liệu Kaggle của bạn tại đây
├── train_resnet.py       # Đọc datase.zip, chia Train (90%) / Val (10%), giữ nguyên Test & huấn luyện ResNet
├── app.py                # Giao diện Web vẽ chữ số viết tay và nhận dạng trực tiếp
├── requirements.txt      # Danh sách thư viện cần thiết
└── README.md             # Hướng dẫn chạy dự án
```

## 2. Hướng dẫn cài đặt và chạy
1. Copy file `datase.zip` của bạn vào bên trong thư mục `MNIST_ResNet/`.
2. Mở Terminal tại thư mục `MNIST_ResNet/` và cài đặt thư viện:
   ```bash
   pip install -r requirements.txt
   ```
3. Chạy huấn luyện mô hình (tự động giải nén `datase.zip` sang thư mục `mnist_data/` và lưu trọng số tốt nhất vào `resnet_mnist.pth`):
   ```bash
   python train_resnet.py
   ```
4. Khởi động giao diện Web:
   ```bash
   python app.py
   ```
