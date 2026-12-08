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

## Cài đặt & Chạy

```bash
cd video-ads-spy-analyzer
pip install -r requirements.txt
streamlit run app.py
```

Hoặc trên Windows, bấm đúp vào file `run.bat`.
