from __future__ import annotations

from pydantic import BaseModel, Field


class VideoAnalysis(BaseModel):
    voice_language: str = Field(
        default="",
        description=(
            "Ngôn ngữ của giọng nói (voice) trong video, viết bằng tiếng Việt. "
            "Ví dụ: 'Tiếng Anh', 'Tiếng Thái', 'Tiếng Tây Ban Nha', 'Tiếng Trung', hoặc 'Không có voice' nếu chỉ có nhạc/âm thanh nền."
        ),
    )
    text_language: str = Field(
        default="",
        description=(
            "Ngôn ngữ CHÍNH của chữ/phụ đề nội dung hiển thị trên màn hình video (on-screen text), viết bằng tiếng Việt. "
            "Bỏ qua logo, watermark hoặc tên thương hiệu tĩnh ở góc màn hình; chỉ xét phụ đề, hook/caption hoặc chữ nội dung chính. "
            "Ví dụ: 'Tiếng Anh', 'Tiếng Hindi', 'Tiếng Thái', 'Tiếng Trung', hoặc 'Không có text' nếu không có chữ nội dung."
        ),
    )
    insight_summary: str = Field(
        default="",
        description=(
            "Tóm tắt ngắn gọn (1-2 câu) bằng tiếng Việt về nội dung và insight thực tế của video này "
            "(nói về sản phẩm/vấn đề gì, đánh vào tâm lý hoặc cách thể hiện nào)."
        ),
    )


class DynamicInsightGroup(BaseModel):
    group_name: str = Field(
        description=(
            "Tên nhóm tổng quan bằng tiếng Việt ngắn gọn, dễ hiểu (3-7 từ), "
            "phản ánh đúng insight chung của nhóm video này (ví dụ: 'Đánh vào nỗi đau mất ngủ', 'Review người thật trải nghiệm', 'Ưu đãi giảm giá trực diện')."
        )
    )
    group_insight: str = Field(
        description="Mô tả ngắn gọn 1-2 câu về insight chung của nhóm video này."
    )
    file_names: list[str] = Field(
        description="Danh sách chính xác tên file (`file_name`) của các video thuộc nhóm này."
    )


class BatchInsightReport(BaseModel):
    overall_summary: str = Field(
        description="Tóm tắt ngắn gọn 1-2 câu bức tranh tổng quan của cả đợt video vừa phân tích."
    )
    groups: list[DynamicInsightGroup] = Field(
        description=(
            "Danh sách các nhóm insight tổng quan được AI tự chia dựa trên insight thực tế của các video trong đợt. "
            "Không chia nhỏ lẻ quá mức (mỗi nhóm nên gom các video có cùng hướng tiếp cận), và mọi video đều phải được xếp vào 1 nhóm."
        )
    )
