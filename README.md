# Video Ads Spy & Insight Analyzer (Local)

Công cụ chạy local giúp phân loại ngôn ngữ Voice & Text trong video quảng cáo đối thủ, dùng AI tự chia nhóm theo Insight thực tế bằng tiếng Việt và tự động chia video vào từng thư mục trên máy.

## Tính năng chính
- **Hỗ trợ cả 2 API Key:**
  - **Google Gemini** (`gemini-3.5-flash-lite`, `gemini-3.5-flash`, `gemini-3.5-pro`): Đọc thẳng file video gốc.
  - **OpenAI** (`whisper-1` + `gpt-4o-mini` / `gpt-4o`): Tách audio + trích xuất keyframes để nhận diện voice và chữ trên màn hình.
- **Tách riêng ngôn ngữ Voice & Text:** Tự nhận diện ngôn ngữ giọng nói (`voice_language`) và ngôn ngữ chữ trên màn hình (`text_language`), không rườm rà dịch nguyên văn.
- **AI tự chia nhóm Insight động:** Không ép vào form cứng; AI đọc insight thực tế của cả đợt video rồi tự đặt tên nhóm bằng tiếng Việt dễ hiểu.
- **Tự động chia thư mục:** Copy hoặc Move video vào các thư mục con mang tên nhóm Insight tiếng Việt (hoặc theo ngôn ngữ Voice / Text).
- **Lưu trữ & Xuất file:** Lưu vào SQLite (`data/spy_analyzer.db`), lọc nhanh theo Nhóm / Ngôn ngữ Voice / Ngôn ngữ Text và xuất CSV / Excel (`.xlsx`).

- **Quét nền:** việc quét chạy tách khỏi giao diện, nên vẫn dùng Thư viện hoặc tải lại trang được trong lúc quét. Đóng cửa sổ `run.bat` thì đợt quét dừng.
- **Tự dừng khi hết quota/tiền/key hết hạn:** app dừng cả đợt, giữ kết quả đã quét và có nút **Quét tiếp** cho các video còn lại.
- **Theo dõi hạn mức:** đếm lượt và token theo từng API Key. Với Gemini đây là số app tự đếm (Google không có API trả về số còn lại); với OpenAI là số do OpenAI trả về.

## Cài đặt & Chạy nhanh (Tự động cài môi trường)

Yêu cầu máy đã cài sẵn **Python 3.10+**. Lần đầu chạy, script sẽ tự động tạo `.venv`, cài toàn bộ thư viện trong `requirements.txt` và kiểm tra/cài `ffmpeg`:

### Windows
Bấm đúp trực tiếp vào file `run.bat` (hoặc chạy `run.bat` trong terminal).

### macOS / Linux
```bash
git clone https://github.com/frogion/tool-creative-analytics.git
cd tool-creative-analytics
chmod +x run.sh
./run.sh
```

### Hoặc cài thủ công
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Chạy test
```bash
python -m unittest discover -s tests -t .
```
Test dùng máy chủ Gemini giả chạy trên máy, không tốn quota.
