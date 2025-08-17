# app.py
# UI Gradio cho mô hình MobileNet phân loại ảnh THẬT / GIẢ
# -------------------------------------------------------
# Cách chạy:
# 1) pip install gradio torch torchvision pillow
# 2) Chỉnh sửa đường dẫn CHECKPOINT_PATH bên dưới tới file .pth của bạn
# 3) python app.py
# 4) Mở link Gradio hiển thị trong terminal

import torch
import torch.nn as nn
import torchvision.transforms as T
from mobilenetv3.mobilenetv3 import mobilenetv3_large
from PIL import Image
import gradio as gr
import os

# ==== Cấu hình ====
CLASS_NAMES = ["Giả", "Thật"]  # sắp xếp theo index 0,1 khớp với mô hình
IMG_SIZE = 224
CHECKPOINT_PATH = "mobilenetv3/pretrained/net_large_epoch_24.pth"  # <-- sửa path nếu cần

# ==== Device ====
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
# ==== Khởi tạo mô hình MobileNet ====
# Bạn có thể đổi v2 thành v3 nếu muốn (mobilenet_v3_small/large)
model = mobilenetv3_large()
# Thay đổi số lớp đầu ra thành 2 class (Giả/Thật)
model.classifier[-1] = nn.Linear(in_features=1280, out_features=2)
model.load_state_dict(torch.load(CHECKPOINT_PATH))
model.to(device)
model.eval()

# ==== Load checkpoint (tự động map CPU nếu không có GPU) ====
if os.path.exists(CHECKPOINT_PATH):
    state = torch.load(CHECKPOINT_PATH, map_location=device)
    # Hỗ trợ cả state_dict thuần hoặc checkpoint có key 'state_dict'
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # Xử lý key thừa "module." nếu từng dùng DataParallel
    new_state = {}
    for k, v in state.items():
        new_state[k.replace("module.", "")] = v
    model.load_state_dict(new_state, strict=False)
else:
    print(f"[⚠] Không tìm thấy checkpoint tại: {CHECKPOINT_PATH}. Sẽ dùng trọng số ngẫu nhiên.")

# ==== Tiền xử lý ảnh ====
preprocess = T.Compose([
    T.Resize((224, 224)),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # Chuẩn ImageNet
])

@torch.no_grad()
def predict(image: Image.Image):
    if image is None:
        return "", {CLASS_NAMES[0]: 0.0, CLASS_NAMES[1]: 0.0}, "Vui lòng chọn ảnh"

    image = image.convert("RGB")
    x = preprocess(image).unsqueeze(0).to(device)

    logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()
    pred_idx = int(probs.argmax())
    pred_label = CLASS_NAMES[pred_idx]
    pred_conf = float(probs[pred_idx])

    # dict xác suất
    prob_dict = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    # Kết luận
    verdict = f"Kết luận: {('THẬT ✅' if pred_label == 'Thật' else 'GIẢ ❌')} — Độ tin cậy: {pred_conf:.2%}"

    # Trả về cho 3 outputs tương ứng [top_label, probs, verdict]
    return pred_label, prob_dict, verdict

# ==== UI với Gradio Blocks ====
with gr.Blocks(title="MobileNet: Ảnh Thật hay Giả") as demo:
    gr.Markdown("""
    # 🔍 Phân loại Ảnh **Thật** / **Giả** bằng MobileNet
    Tải một bức ảnh hoặc dùng webcam. Ứng dụng sẽ dự đoán và hiển thị độ tin cậy.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            img = gr.Image(type="pil", label="Ảnh đầu vào", sources=["upload", "clipboard", "webcam"], height=360)
            btn = gr.Button("🔮 Dự đoán", variant="primary")
            ex = gr.Examples(
                examples=[],
                inputs=img,
                label="Ví dụ (tuỳ chọn)"
            )
        with gr.Column(scale=1):
            top_label = gr.Label(num_top_classes=1, label="Dự đoán")
            probs = gr.Label(label="Xác suất từng lớp")
            verdict = gr.Markdown("Kết luận sẽ hiển thị ở đây")

    btn.click(fn=predict, inputs=img, outputs=[top_label, probs, verdict])
    img.change(fn=predict, inputs=img, outputs=[top_label, probs, verdict])  # Tự chạy khi đổi ảnh

    gr.Markdown("""
    ### Ghi chú
    - Sửa biến `CHECKPOINT_PATH` trong mã nguồn để trỏ đến file `.pth` của bạn.
    - Mô hình được giả định huấn luyện với 2 lớp theo thứ tự: `Giả` (index 0), `Thật` (index 1). Hãy đảm bảo trật tự nhãn khớp với lúc training.
    - Nếu bạn từng huấn luyện bằng `nn.DataParallel`, đoạn mã đã tự bỏ prefix `module.` trong checkpoint.
    - Chạy được trên CPU hoặc GPU (nếu có CUDA).
    """)

if __name__ == "__main__":
    # share=True nếu muốn public link (cẩn trọng khi dùng mạng công cộng)
    demo.launch(server_name="127.0.0.1", server_port=7860, share=True)