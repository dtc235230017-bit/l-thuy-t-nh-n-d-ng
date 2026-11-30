import base64
import io
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import gradio as gr

from train_resnet import MNISTResNet18

# ==========================================
# 1. KHỞI TẠO MÔ HÌNH RESNET
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MNISTResNet18(num_classes=10).to(device)
model.load_state_dict(torch.load("resnet18_mnist.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# ==========================================
# 2. XỬ LÝ ẢNH & TÁCH DÃY CHỮ SỐ (SEGMENTATION)
# ==========================================
def extract_digits_from_image(img_rgb, is_uploaded=False):
    if img_rgb is None:
        return None, "---", []

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    if is_uploaded:
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        if np.mean(blurred) > 127:
            binary = cv2.adaptiveThreshold(
                blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 25, 12
            )
        else:
            _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.dilate(binary, kernel, iterations=1)
    else:
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = binary.shape
    min_h = max(12, int(img_h * 0.08))

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if h >= min_h and w >= 4 and (w * h) >= 50:
            boxes.append((x, y, w, h))

    if not boxes:
        return img_rgb, "Không tìm thấy số!", []

    boxes = sorted(boxes, key=lambda b: b[0])

    # Thêm lề trắng rộng xung quanh để nhãn dự đoán nằm trọn bên trong khung, không bị che/cắt
    pad_top, pad_bottom, pad_side = 42, 24, 24
    annotated_img = cv2.copyMakeBorder(
        img_rgb, pad_top, pad_bottom, pad_side, pad_side,
        cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )

    predicted_sequence = ""
    detail_rows = []

    for idx, (x, y, w, h) in enumerate(boxes, start=1):
        digit_roi = binary[y:y + h, x:x + w]

        pil_digit = Image.fromarray(digit_roi)
        if w > h:
            new_w, new_h = 20, max(1, int(round(20 * h / w)))
        else:
            new_h, new_w = 20, max(1, int(round(20 * w / h)))

        resized = pil_digit.resize((new_w, new_h), Image.Resampling.LANCZOS)
        canvas_28 = Image.new("L", (28, 28), 0)
        paste_x = (28 - new_w) // 2
        paste_y = (28 - new_h) // 2
        canvas_28.paste(resized, (paste_x, paste_y))

        tensor_img = transform(canvas_28).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(tensor_img)
            probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

        pred_digit = int(np.argmax(probs))
        confidence = float(probs[pred_digit]) * 100.0
        predicted_sequence += str(pred_digit)

        px, py = x + pad_side, y + pad_top
        cv2.rectangle(annotated_img, (px - 3, py - 3), (px + w + 3, py + h + 3), (16, 185, 129), 2)

        label_text = f"{pred_digit} ({confidence:.0f}%)"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bg_y1 = max(2, py - th - 10)
        bg_y2 = py - 3
        cv2.rectangle(annotated_img, (px - 3, bg_y1), (px + tw + 5, bg_y2), (16, 185, 129), -1)
        cv2.putText(
            annotated_img, label_text, (px + 1, bg_y2 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

        detail_rows.append([f"Vị trí #{idx}", str(pred_digit), f"{confidence:.2f}%"])

    return annotated_img, predicted_sequence, detail_rows


def predict_from_canvas_b64(b64_data):
    if not b64_data or "," not in b64_data:
        return None, "---", []
    header, encoded = b64_data.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    rgb = np.array(pil_img)
    return extract_digits_from_image(rgb, is_uploaded=False)


def predict_from_upload(uploaded_img):
    if uploaded_img is None:
        return None, "---", []
    return extract_digits_from_image(uploaded_img, is_uploaded=True)


# ==========================================
# 3. GIAO DIỆN WEB & BẢNG VẼ CANVAS TRỰC TIẾP
# ==========================================
custom_css = """
.main-header {
    text-align: center;
    background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
    color: white;
    padding: 20px;
    border-radius: 14px;
    margin-bottom: 14px;
    box-shadow: 0 4px 15px rgba(59, 130, 246, 0.25);
}
.main-header h1 {
    margin: 0;
    font-size: 25px;
    font-weight: 700;
    color: white !important;
}
.main-header p {
    margin: 6px 0 0 0;
    font-size: 14px;
    color: #e0f2fe !important;
}
.result-banner input {
    font-size: 36px !important;
    font-weight: 800 !important;
    text-align: center !important;
    color: #059669 !important;
    letter-spacing: 6px !important;
    background-color: #ecfdf5 !important;
    border: 2px solid #10b981 !important;
    border-radius: 10px !important;
}
#annotated-box img {
    object-fit: contain !important;
    width: 100% !important;
    height: 100% !important;
}
#canvas-b64-bridge {
    display: none !important;
}
"""

canvas_html = """
<div style="position: relative; width: 100%; border: 2px solid #cbd5e1; border-radius: 12px; background: #ffffff; overflow: hidden; box-shadow: inset 0 1px 4px rgba(0,0,0,0.06);">
    <button type="button" onclick="window.clearDigitCanvas()"
        style="position: absolute; top: 10px; right: 10px; z-index: 10; background: #f1f5f9; border: 1px solid #cbd5e1; color: #334155; padding: 5px 12px; border-radius: 8px; font-size: 13px; font-weight: 600; cursor: pointer;">
        ↺ Làm mới
    </button>
    <canvas id="digit-draw-canvas" width="760" height="250"
        style="display: block; width: 100%; height: 250px; cursor: default; touch-action: none;">
    </canvas>
</div>
"""

canvas_js = """
() => {
    function initCanvas() {
        const canvas = document.getElementById('digit-draw-canvas');
        if (!canvas || canvas.dataset.ready) return;
        canvas.dataset.ready = "1";
        const ctx = canvas.getContext('2d');

        function resetBg() {
            ctx.fillStyle = '#ffffff';
            ctx.fillRect(0, 0, canvas.width, canvas.height);
        }
        resetBg();

        let drawing = false;

        function getPos(e) {
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;
            const clientX = e.touches ? e.touches[0].clientX : e.clientX;
            const clientY = e.touches ? e.touches[0].clientY : e.clientY;
            return {
                x: (clientX - rect.left) * scaleX,
                y: (clientY - rect.top) * scaleY
            };
        }

        function syncToGradio() {
            const box = document.querySelector('#canvas-b64-bridge textarea, #canvas-b64-bridge input');
            if (box) {
                box.value = canvas.toDataURL('image/png');
                box.dispatchEvent(new Event('input', { bubbles: true }));
            }
        }

        function startDraw(e) {
            e.preventDefault();
            drawing = true;
            const p = getPos(e);
            ctx.beginPath();
            ctx.moveTo(p.x, p.y);
            ctx.lineWidth = 13;
            ctx.lineCap = 'round';
            ctx.lineJoin = 'round';
            ctx.strokeStyle = '#000000';
            ctx.lineTo(p.x + 0.1, p.y + 0.1);
            ctx.stroke();
        }

        function moveDraw(e) {
            if (!drawing) return;
            e.preventDefault();
            const p = getPos(e);
            ctx.lineTo(p.x, p.y);
            ctx.stroke();
        }

        function endDraw(e) {
            if (!drawing) return;
            drawing = false;
            ctx.closePath();
            syncToGradio();
        }

        canvas.addEventListener('mousedown', startDraw);
        canvas.addEventListener('mousemove', moveDraw);
        window.addEventListener('mouseup', endDraw);

        canvas.addEventListener('touchstart', startDraw, { passive: false });
        canvas.addEventListener('touchmove', moveDraw, { passive: false });
        window.addEventListener('touchend', endDraw);

        window.clearDigitCanvas = function() {
            resetBg();
            syncToGradio();
        };
    }

    setTimeout(initCanvas, 200);
}
"""

with gr.Blocks(title="Nhận dạng Dãy Chữ số - ResNet") as demo:
    gr.HTML(
        """
        <div class="main-header">
            <h1>🔢 HỆ THỐNG NHẬN DẠNG DÃY CHỮ SỐ VIẾT TAY (RESNET)</h1>
            <p>Đưa chuột vào bảng vẽ để viết trực tiếp dãy số hoặc tải ảnh lên, sau đó nhấn Nhận dạng</p>
        </div>
        """
    )

    with gr.Row():
        # CỘT TRÁI: BẢNG VẼ TRỰC TIẾP & TẢI ẢNH LÊN
        with gr.Column(scale=6):
            with gr.Tabs():
                with gr.TabItem("✍️ Vẽ dãy chữ số"):
                    gr.HTML(canvas_html)
                    canvas_b64_input = gr.Textbox(elem_id="canvas-b64-bridge", label="bridge")
                    run_sketch_btn = gr.Button("🚀 Nhận dạng dãy số", variant="primary", size="lg")

                with gr.TabItem("🖼️ Tải ảnh lên"):
                    upload_image = gr.Image(
                        label="Chọn hoặc kéo thả ảnh dãy số vào đây (PNG, JPG)",
                        type="numpy",
                        height=250
                    )
                    run_upload_btn = gr.Button("🚀 Nhận dạng ảnh tải lên", variant="primary", size="lg")

        # CỘT PHẢI: KẾT QUẢ NHẬN DẠNG & ĐỊNH VỊ
        with gr.Column(scale=5):
            sequence_output = gr.Textbox(
                label="🎯 DÃY SỐ NHẬN DẠNG ĐƯỢC",
                value="---",
                interactive=False,
                elem_classes=["result-banner"]
            )
            annotated_output = gr.Image(
                label="📍 Định vị & Phân tích từng chữ số",
                interactive=False,
                height=240,
                elem_id="annotated-box"
            )

    # HÀNG DƯỚI: BẢNG ĐỘ TIN CẬY CHI TIẾT
    with gr.Row():
        table_output = gr.Dataframe(
            headers=["Thứ tự", "Chữ số", "Độ tin cậy"],
            datatype=["str", "str", "str"],
            label="📊 Bảng độ chính xác chi tiết",
            interactive=False
        )

    run_sketch_btn.click(
        fn=predict_from_canvas_b64,
        inputs=canvas_b64_input,
        outputs=[annotated_output, sequence_output, table_output]
    )

    run_upload_btn.click(
        fn=predict_from_upload,
        inputs=upload_image,
        outputs=[annotated_output, sequence_output, table_output]
    )

if __name__ == "__main__":
    demo.launch(
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=custom_css,
        js=canvas_js
    )