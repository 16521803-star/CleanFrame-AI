# RemoveTagAI — Công cụ tự động nhận dạng & loại bỏ Watermark Video Meta AI

Ứng dụng Web chạy **100% local (offline)** trên Windows, sử dụng **Python (FastAPI + OpenCV) + FFmpeg**.

## Tính năng chính
- **Tự động nhận dạng Watermark (Auto-Detect)**: Tự động phân tích đa khung hình (temporal persistent gradient) để tìm chính xác vị trí logo/chữ `Meta AI` tĩnh hoặc bán trong suốt ngay khi tải video lên.
- **Tùy chỉnh trực quan trên khung hình**: Kéo di chuyển, co giãn 4 góc, vẽ thêm nhiều vùng chọn, hoặc dùng các Preset góc mặc định cho Meta AI.
- **4 chế độ xử lý linh hoạt**:
  1. **Nhanh (FFmpeg Delogo)**: Xử lý trong vài giây, giữ nguyên âm thanh và chất lượng video.
  2. **Đẹp (Smart Inpaint — Telea)**: Tự tách nét chữ/logo bên trong khung chọn (`Smart Mask`) và phục hồi nền tự nhiên.
  3. **Mịn (Smart Inpaint — Navier-Stokes)**: Phù hợp với nền có chi tiết phức tạp.
  4. **Crop viền sạch 100%**: Cắt gọn dải viền chứa watermark, không để lại bất kỳ dấu vết nào.
- **Xem trước Before / After**: Kéo thanh trượt so sánh ảnh gốc và ảnh đã xóa trên bất kỳ khung hình nào trước khi xuất video.
- **Xóa Metadata AI**: Tùy chọn loại bỏ metadata (`-map_metadata -1`) khỏi file MP4 đầu ra.

## Cách chạy nhanh
1. Nhấp đúp vào file **`start.bat`** (tự động khởi động server và mở trình duyệt tại `http://127.0.0.1:8000`).
2. Hoặc chạy từ terminal:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
   ```
