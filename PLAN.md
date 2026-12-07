# RemoveTagAI — Local Project Plan & Tracking

## 1. Mục tiêu
Xây dựng Web App chạy **100% local (CPU, Windows)** để **tự động nhận dạng và xóa sạch watermark động của video Meta AI** (`✿ Meta AI` nhảy vị trí theo thời gian) mà không làm mờ nền, giữ nguyên âm thanh và chất lượng video.

## 2. Kiến trúc hiện tại
- **Backend**: FastAPI + Uvicorn ([app.py](app.py))
- **Core xử lý**: OpenCV + NumPy + FFmpeg 8.1 ([processor.py](processor.py))
- **Template chuẩn**: [assets/meta_ai_template.png](assets/meta_ai_template.png) (165×32px, chiết xuất sạch nền từ video Meta AI thực tế)
- **Frontend**: HTML/CSS/JS thuần ([static/index.html](static/index.html), [static/style.css](static/style.css), [static/app.js](static/app.js))
- **Launcher**: [start.bat](start.bat) (chạy tại `http://127.0.0.1:8000`)

## 3. Tiến độ thực hiện (Tracking)

### Đã hoàn thành
- [x] Khởi tạo môi trường Python `.venv` (FastAPI, Uvicorn, OpenCV, NumPy) + tích hợp FFmpeg.
- [x] Giao diện Web Studio: kéo thả video, timeline scrubber, vẽ/kéo chỉnh vùng chọn, preset góc, xem trước Before/After dạng thanh kéo, thanh tiến trình real-time, phát & tải video kết quả.
- [x] **Auto-Detect Watermark động (`detect_meta_ai_dynamic`)**:
  - Quét đa tỷ lệ toàn khung hình bằng `meta_ai_template.png` trên ảnh white top-hat.
  - Tự tách thành các đoạn thời gian (`start_t` → `end_t`) theo từng vị trí nhảy của chữ `✿ Meta AI`.
  - Fallback sang bộ phát hiện cạnh tĩnh nếu là watermark khác không phải Meta AI.
- [x] **Bộ xóa Hybrid độ chính xác cao (`_clean_meta_template_region`)**:
  - **Per-frame micro-alignment (±14px)**: tự bám theo khi chữ `Meta AI` trượt nhẹ lúc fade-in/fade-out.
  - **Reverse Alpha Blending + Guided Inpaint**: khôi phục chi tiết nền sắc nét dưới chữ bán trong suốt (tóc, áo, viền vật thể) thay vì xóa nhòe cả khối chữ nhật.
  - **Petal-aware spinning icon cleaner**: phát hiện đúng cánh hoa xoay bên trái để xóa sạch 100% cánh trắng mà không làm hỏng chi tiết tối phía sau (như nút áo).
- [x] Hỗ trợ 4 chế độ: `Smart Inpaint (Telea)`, `Smart Inpaint (NS)`, `FFmpeg Delogo (theo đoạn thời gian)`, `Crop viền`.
- [x] **Batch Processing**: tab **📦 Xử lý hàng loạt** cho phép kéo thả nhiều video, chọn thư mục xuất bằng hộp thoại Windows (`📁 Chọn...`), tự động nhận dạng & xuất hàng loạt vào folder chỉ định, kèm nút mở nhanh Windows Explorer (`explorer.exe`).
- [x] **Quét QR tải về điện thoại qua Wi-Fi LAN**: server bind `0.0.0.0:8000`, tạo mã QR SVG (`/api/lan-share`) mở trang gallery mobile `/m/{token}` để xem & tải từng video hoặc tải cả bộ `.ZIP` về S24 Ultra.
- [x] **AI Inpainting (LaMa ONNX CPU)** ([lama_inpainter.py](lama_inpainter.py)): tích hợp model `models/lama_fp32.onnx` (~198MB, tự tải 1 lần) chạy qua `onnxruntime` với kỹ thuật crop vùng `512×512` cục bộ → xóa sạch **100% không còn bóng mờ** kể cả trên tóc/áo/vật thể phức tạp.
- [x] **Hỗ trợ nhận dạng đa nền tảng** ([watermark_profiles.py](watermark_profiles.py)): chọn profile **Tự động tất cả / Meta AI / Sora (OpenAI) / Kling AI / Runway / Google Veo / Phụ đề tĩnh (Hardcoded Subtitles)** ở cả chế độ Đơn lẻ và Hàng loạt.
- [x] **Trình duyệt thư mục trên Web** (`/api/browse-folders`, `/api/create-folder`): chọn ổ đĩa, thư mục xuất và tạo thư mục mới trực tiếp trên trình duyệt.
- [x] Tùy chọn xóa metadata AI (`-map_metadata -1`).

### Hướng nâng cấp tiếp theo (nếu thương mại hóa)
- [ ] **Đóng gói App Desktop Windows 1-click (`.exe`)**: PyWebView / PyInstaller nhúng sẵn FFmpeg + model.
- [ ] **Hệ thống License Key + Cập nhật Template online**: bán bản quyền theo máy / theo năm.
- [ ] **Dọn file tạm tự động**: tự xóa file cũ trong `data/uploads/` và `data/outputs/` sau N giờ hoặc thêm nút "Dọn bộ nhớ đệm" trên UI.

## 4. Ghi chú kỹ thuật quan trọng (tránh debug lại)
- **Đặc trưng watermark Meta AI**: bán trong suốt màu trắng, icon hoa 8 cánh bên trái xoay liên tục, cả cụm nhảy vị trí mỗi ~4.4s (thường ở vùng trên-phải `~25% H` và dưới-trái `~75% H`), và trượt nhẹ vài pixel lúc fade-out.
- **Tránh deadlock FFmpeg trên Windows**: luôn truyền `-v error` và ghi `stderr` ra `tempfile.TemporaryFile()` thay vì `subprocess.PIPE` khi đọc `stdout` hoặc ghi `stdin`.
