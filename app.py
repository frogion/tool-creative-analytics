from __future__ import annotations

import io
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from src.ai_analyzer import RateLimiter, analyze_single_video, group_videos_by_insight
from src.database import (
    create_batch,
    delete_batches,
    get_api_usage_stats,
    init_db,
    list_analyzed_file_names,
    list_batches,
    merge_batches,
    query_videos,
    save_video_result,
    update_batch_errors,
    update_batch_name,
    update_batch_report,
    update_video_insight_group,
    update_video_organized_path,
)
from src.video_utils import organize_videos_by_group, scan_video_folder

APP_DIR = (
    Path(sys.executable).resolve().parent
    if getattr(sys, "frozen", False)
    else Path(__file__).resolve().parent
)
DATA_DIR = APP_DIR / "data"
ENV_PATH = APP_DIR / ".env"

load_dotenv(ENV_PATH)
init_db()

FIELD_LABELS = {
    "insight_group": "Nhóm Insight (Tiếng Việt)",
    "voice_language": "Ngôn ngữ Voice",
    "text_language": "Ngôn ngữ Text",
}

SCAN_TARGET_LABELS = {
    "voice": "Ngôn ngữ Voice",
    "text": "Ngôn ngữ Text",
    "insight": "Insight",
}
TARGET_LABEL_TO_KEY = {label: key for key, label in SCAN_TARGET_LABELS.items()}
TARGET_TO_GROUP_FIELD = {
    "insight": "insight_group",
    "voice": "voice_language",
    "text": "text_language",
}


def _save_api_key_to_env(env_name: str, value: str) -> None:
    """Save or update an API key in the local .env file."""
    lines: list[str] = []
    if ENV_PATH.exists():
        lines = ENV_PATH.read_text(encoding="utf-8").splitlines()

    updated = False
    new_lines: list[str] = []
    for line in lines:
        if line.strip().startswith(f"{env_name}="):
            new_lines.append(f"{env_name}={value}")
            updated = True
        else:
            new_lines.append(line)
    if not updated:
        new_lines.append(f"{env_name}={value}")

    ENV_PATH.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.environ[env_name] = value

st.set_page_config(
    page_title="Video Ads Spy & Insight Analyzer",
    page_icon="🎬",
    layout="wide",
)

st.title("🎬 Video Ads Spy & Insight Analyzer (Local)")
st.caption(
    "Phân loại ngôn ngữ Voice & Text trong video, AI tự chia nhóm theo Insight thực tế bằng tiếng Việt "
    "và tự động chia thư mục video trên máy."
)


def _render_sidebar() -> tuple[str, str, str, int, float | None, int, int, int]:
    with st.sidebar:
        st.header("⚙️ Cấu hình AI API")
        provider = st.radio(
            "Chọn AI Provider",
            options=["Google Gemini", "OpenAI"],
            help="Gemini đọc thẳng file video gốc. OpenAI dùng Whisper + GPT-4o Vision.",
        )

        if provider == "Google Gemini":
            env_name = "GEMINI_API_KEY"
            env_key = os.getenv(env_name, "")
            api_key = st.text_input(
                "Gemini API Key",
                value=env_key,
                type="password",
                placeholder="AIza...",
            )
            if st.button("💾 Lưu Gemini API Key", use_container_width=True):
                _save_api_key_to_env(env_name, api_key.strip())
                st.success("Đã lưu Gemini API Key vào máy (.env)!")
            model_choice = st.selectbox(
                "Model Gemini",
                options=[
                    "gemini-3.5-flash-lite",
                    "gemini-3.5-flash",
                    "gemini-3.5-pro",
                    "Tự nhập tên model",
                ],
                index=0,
            )
            if model_choice == "Tự nhập tên model":
                model = st.text_input("Tên model Gemini", value="gemini-3.5-flash-lite")
            else:
                model = model_choice
            max_frames = 8
        else:
            env_name = "OPENAI_API_KEY"
            env_key = os.getenv(env_name, "")
            api_key = st.text_input(
                "OpenAI API Key",
                value=env_key,
                type="password",
                placeholder="sk-...",
            )
            if st.button("💾 Lưu OpenAI API Key", use_container_width=True):
                _save_api_key_to_env(env_name, api_key.strip())
                st.success("Đã lưu OpenAI API Key vào máy (.env)!")
            model_choice = st.selectbox(
                "Model OpenAI",
                options=["gpt-4o-mini", "gpt-4o", "Tự nhập tên model"],
                index=0,
            )
            if model_choice == "Tự nhập tên model":
                model = st.text_input("Tên model OpenAI", value="gpt-4o-mini")
            else:
                model = model_choice
            max_frames = st.slider(
                "Số khung hình (keyframes) trích xuất mỗi video",
                min_value=4,
                max_value=14,
                value=8,
            )

        st.divider()
        trim_long_videos = st.checkbox(
            "Cắt ngắn video dài (60–120s đầu)",
            value=True,
            help="Chỉ cắt phần đầu đối với những video dài hơn ngưỡng đã chọn; video ngắn hơn vẫn phân tích toàn bộ.",
        )
        max_duration_seconds: float | None = None
        if trim_long_videos:
            max_duration_seconds = float(
                st.slider(
                    "Giới hạn thời lượng phân tích (giây)",
                    min_value=60,
                    max_value=120,
                    value=90,
                    step=15,
                )
            )
        max_workers = st.slider(
            "Số luồng xử lý song song",
            min_value=1,
            max_value=10,
            value=4,
            step=1,
            help="Tăng số luồng giúp phân tích nhiều video cùng lúc nhanh hơn (khuyến nghị 4–6; giảm xuống nếu gặp giới hạn rate limit).",
        )
        max_rpm = int(
            st.number_input(
                "Giới hạn RPM (0 = không giới hạn)",
                min_value=0,
                max_value=5000,
                value=15 if provider == "Google Gemini" else 0,
                step=1,
                help=(
                    "Số request tối đa mỗi phút theo hạn mức API Key của bạn "
                    "(ví dụ Gemini 3.5 Flash Lite Free Tier là 15 RPM). "
                    "App sẽ tự giãn nhịp giữa các luồng để tránh lỗi 429."
                ),
            )
        )
        max_rpd = int(
            st.number_input(
                "Giới hạn RPD (0 = không giới hạn)",
                min_value=0,
                max_value=100000,
                value=500 if provider == "Google Gemini" else 0,
                step=50,
                help="Số request tối đa mỗi ngày của model (ví dụ Gemini 3.5 Flash Lite Free Tier là 500 RPD).",
            )
        )

        st.divider()
        stats = get_api_usage_stats(provider=provider, model=model)
        rpm_text = f"{stats['rpm_used']} / {max_rpm}" if max_rpm > 0 else f"{stats['rpm_used']}"
        rpd_text = f"{stats['rpd_used']} / {max_rpd}" if max_rpd > 0 else f"{stats['rpd_used']}"
        st.caption(f"📊 **Quota & Token (`{model}`)**")
        c_q1, c_q2 = st.columns(2)
        c_q1.metric("RPM (60s)", rpm_text)
        c_q2.metric("RPD (hôm nay)", rpd_text)
        st.caption(f"Token: **{stats['tpm_used']:,}** /60s · **{stats['tokens_today']:,}** hôm nay")
    return provider, api_key.strip(), model.strip(), max_frames, max_duration_seconds, max_workers, max_rpm, max_rpd


def _format_batch_label(batch: dict) -> str:
    """Format batch dropdown label with optional user-defined batch_name."""
    name = (batch.get("batch_name") or "").strip()
    if name:
        return f"#{batch['id']} | {name} ({batch['created_at']})"
    return f"Đợt #{batch['id']} ({batch['created_at']} - {batch['provider']})"


def _select_quick_preview(state_key: str, file_name: str) -> None:
    """Callback to select a video in the Quick Preview selectbox and scroll to it."""
    st.session_state[state_key] = file_name
    st.session_state[f"{state_key}_scroll_seq"] = st.session_state.get(f"{state_key}_scroll_seq", 0) + 1


def _render_quick_video_preview(
    records: list[dict],
    state_key: str,
    fallback_records: list[dict] | None = None,
) -> None:
    """Render the Quick Video Preview panel driven by file_name in session_state."""
    if not records and not fallback_records:
        return

    by_name: dict[str, dict] = {}
    for r in (fallback_records or []):
        if r.get("file_name"):
            by_name[r["file_name"]] = r
    for r in records:
        if r.get("file_name"):
            by_name[r["file_name"]] = r

    options = list(dict.fromkeys(r["file_name"] for r in records if r.get("file_name")))
    selected_in_state = st.session_state.get(state_key)
    if selected_in_state and selected_in_state in by_name and selected_in_state not in options:
        options = [selected_in_state] + options

    if not options:
        return
    if st.session_state.get(state_key) not in options:
        st.session_state[state_key] = options[0]

    anchor_id = f"quick-preview-{state_key}"
    st.divider()
    st.markdown(f'<div id="{anchor_id}"></div>', unsafe_allow_html=True)
    st.subheader("🔍 Xem nhanh Video")

    scroll_seq = st.session_state.get(f"{state_key}_scroll_seq", 0)
    last_scrolled_seq = st.session_state.get(f"{state_key}_last_scrolled_seq", 0)
    if scroll_seq > last_scrolled_seq:
        st.session_state[f"{state_key}_last_scrolled_seq"] = scroll_seq
        components.html(
            f"""
            <!-- scroll-seq:{scroll_seq} -->
            <script>
            (function() {{
                function doScroll() {{
                    const doc = window.parent.document;
                    const el = doc.getElementById("{anchor_id}");
                    if (!el) return;
                    el.scrollIntoView({{ behavior: "smooth", block: "start" }});
                    const containers = doc.querySelectorAll(
                        'section[data-testid="stMain"], div[data-testid="stAppViewContainer"]'
                    );
                    containers.forEach(function(c) {{
                        if (c.scrollHeight > c.clientHeight) {{
                            const rect = el.getBoundingClientRect();
                            const cRect = c.getBoundingClientRect();
                            const targetTop = c.scrollTop + (rect.top - cRect.top) - 16;
                            c.scrollTo({{ top: Math.max(0, targetTop), behavior: "smooth" }});
                        }}
                    }});
                }}
                setTimeout(doScroll, 120);
                setTimeout(doScroll, 400);
            }})();
            </script>
            """,
            height=0,
        )

    def _fmt(fn: str) -> str:
        rec = by_name.get(fn, {})
        prefix = f"#{rec['id']} | " if rec.get("id") else ""
        grp = rec.get("insight_group") or rec.get("voice_language") or "Chưa phân nhóm"
        return f"{prefix}{fn} ({grp})"

    chosen_fn = st.selectbox(
        "Chọn video",
        options=options,
        format_func=_fmt,
        key=state_key,
    )
    item = by_name[chosen_fn]

    c_vid, c_info = st.columns([1, 2])
    with c_vid:
        play_path = item.get("organized_path") or item.get("source_path")
        if play_path and Path(play_path).exists():
            st.video(play_path)
        elif item.get("source_path") and Path(item["source_path"]).exists():
            st.video(item["source_path"])
        else:
            st.warning("Không tìm thấy file video trên ổ cứng.")

    with c_info:
        st.markdown(f"**📁 Nhóm Insight:** `{item.get('insight_group') or 'Chưa phân nhóm'}`")
        st.markdown(f"**🎙️ Ngôn ngữ Voice:** `{item.get('voice_language')}`")
        st.markdown(f"**🔤 Ngôn ngữ Text:** `{item.get('text_language')}`")
        st.markdown(f"**💡 Insight thực tế:** {item.get('insight_summary')}")
        st.caption(f"File gốc: `{item.get('source_path', '')}`")
        if item.get("organized_path"):
            st.caption(f"Đã chia vào: `{item.get('organized_path')}`")


def _render_batch_report(
    report_dict: dict,
    preview_state_key: str | None = None,
    key_prefix: str = "batch",
) -> None:
    if not report_dict:
        return
    st.subheader("📊 Các nhóm Insight AI vừa phân loại")
    overall = report_dict.get("overall_summary", "")
    if overall:
        st.info(overall)

    groups = report_dict.get("groups", [])
    if not groups:
        return

    total = sum(len(g.get("file_names", [])) for g in groups)
    sorted_groups = sorted(groups, key=lambda g: len(g.get("file_names", [])), reverse=True)
    rows = [
        {
            "Nhóm Insight": g.get("group_name", "Nhóm"),
            "Số lượng": len(g.get("file_names", [])),
            "Tỷ lệ (%)": round(len(g.get("file_names", [])) * 100 / total, 1) if total else 0.0,
            "Insight chung": g.get("group_insight", ""),
        }
        for g in sorted_groups
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    for g_idx, grp in enumerate(sorted_groups):
        file_names = grp.get("file_names", [])
        if file_names:
            with st.expander(f"{grp.get('group_name', 'Nhóm')} ({len(file_names)} video)"):
                for f_idx, fn in enumerate(file_names):
                    if preview_state_key:
                        c_fn, c_btn = st.columns([5, 1])
                        c_fn.write(f"- {fn}")
                        c_btn.button(
                            "👁️ Xem",
                            key=f"{key_prefix}_g{g_idx}_f{f_idx}",
                            on_click=_select_quick_preview,
                            args=(preview_state_key, fn),
                        )
                    else:
                        st.write(f"- {fn}")


def _render_language_breakdown(
    records: list[dict],
    preview_state_key: str | None = None,
    key_prefix: str = "lang",
) -> None:
    """Render summary tables and file lists grouped by voice_language and text_language."""
    if not records:
        return

    has_voice = any(bool(r.get("voice_language")) for r in records)
    has_text = any(bool(r.get("text_language")) for r in records)
    if not has_voice and not has_text:
        return

    def _build_lang_summary(field: str, label_col: str) -> tuple[pd.DataFrame, dict[str, list[str]]]:
        grouped: dict[str, list[str]] = {}
        for r in records:
            lang = r.get(field) or "Không rõ"
            grouped.setdefault(lang, []).append(r.get("file_name", ""))
        total = len(records)
        rows = [
            {
                label_col: lang,
                "Số lượng": len(files),
                "Tỷ lệ (%)": round(len(files) * 100 / total, 1) if total else 0.0,
            }
            for lang, files in sorted(grouped.items(), key=lambda kv: len(kv[1]), reverse=True)
        ]
        return pd.DataFrame(rows), grouped

    def _render_single_lang(field: str, title: str, label_col: str) -> None:
        st.markdown(title)
        df_lang, grp_lang = _build_lang_summary(field, label_col)
        st.dataframe(df_lang, width="stretch", hide_index=True)
        for l_idx, (lang, files) in enumerate(
            sorted(grp_lang.items(), key=lambda kv: len(kv[1]), reverse=True)
        ):
            with st.expander(f"{lang} ({len(files)} video)"):
                for f_idx, fn in enumerate(files):
                    if preview_state_key:
                        c_fn, c_btn = st.columns([5, 1])
                        c_fn.write(f"- {fn}")
                        c_btn.button(
                            "👁️ Xem",
                            key=f"{key_prefix}_{field}_l{l_idx}_f{f_idx}",
                            on_click=_select_quick_preview,
                            args=(preview_state_key, fn),
                        )
                    else:
                        st.write(f"- {fn}")

    if has_voice and has_text:
        col_v, col_t = st.columns(2)
        with col_v:
            _render_single_lang("voice_language", "#### 🎙️ Theo Ngôn ngữ Voice", "Ngôn ngữ Voice")
        with col_t:
            _render_single_lang("text_language", "#### 🔤 Theo Ngôn ngữ Text", "Ngôn ngữ Text")
    elif has_voice:
        _render_single_lang("voice_language", "#### 🎙️ Theo Ngôn ngữ Voice", "Ngôn ngữ Voice")
    else:
        _render_single_lang("text_language", "#### 🔤 Theo Ngôn ngữ Text", "Ngôn ngữ Text")


def _render_scan_mode_selector() -> list[str]:
    """Render initial scan mode selection and return selected target keys."""
    st.subheader("1. Chọn chế độ quét & phân tích")
    scan_mode = st.segmented_control(
        "Chế độ quét",
        options=["Ngôn ngữ & Insight (Đầy đủ)", "Quét riêng từng mục"],
        default="Ngôn ngữ & Insight (Đầy đủ)",
        key="scan_mode_control",
    )
    if scan_mode == "Quét riêng từng mục":
        selected_labels = st.pills(
            "Chọn mục cần quét",
            options=list(SCAN_TARGET_LABELS.values()),
            selection_mode="multi",
            default=[SCAN_TARGET_LABELS["voice"]],
            key="scan_custom_targets",
        )
        scan_targets = [
            TARGET_LABEL_TO_KEY[lbl]
            for lbl in (selected_labels or [])
            if lbl in TARGET_LABEL_TO_KEY
        ]
        if not scan_targets:
            st.warning("Vui lòng chọn ít nhất 1 mục cần quét (Ngôn ngữ Voice, Ngôn ngữ Text hoặc Insight).")
        return scan_targets
    return ["voice", "text", "insight"]


def _finalize_batch_after_scan(
    batch_id: int,
    analyzed_records: list[dict],
    total: int,
    provider: str,
    api_key: str,
    model: str,
    has_insight: bool,
    scan_targets: list[str],
    resolved_output_folder: str,
    org_mode: str,
    group_fields: list[str],
    rate_limiter: RateLimiter | None = None,
    errors: list[str] | None = None,
    stopped_early: bool = False,
) -> None:
    """Run Step 2 (AI grouping + folder organization + DB report update) for completed records."""
    errs = list(errors or [])
    report_dict: dict | None = None
    overall_summary = ""
    group_count = 0

    if has_insight:
        with st.spinner("🧠 AI đang gom các video thành các nhóm Insight tổng quan bằng tiếng Việt..."):
            report, group_err = group_videos_by_insight(
                records=analyzed_records,
                provider=provider,
                api_key=api_key,
                model=model,
                rate_limiter=rate_limiter,
            )
        if group_err:
            st.warning(f"⚠️ Không thể tự động chia nhóm bằng AI (đã gom tạm vào 1 nhóm). Lỗi: {group_err}")
        report_dict = report.model_dump()
        overall_summary = report.overall_summary
        group_count = len(report.groups)

        file_to_group: dict[str, str] = {}
        for grp in report.groups:
            for fn in grp.file_names:
                file_to_group[fn] = grp.group_name

        for rec in analyzed_records:
            gname = file_to_group.get(rec["file_name"], "Nhóm khác")
            rec["insight_group"] = gname
            if rec.get("id"):
                update_video_insight_group(rec["id"], gname)
    else:
        target_names = ", ".join(SCAN_TARGET_LABELS[t] for t in scan_targets)
        overall_summary = f"Đã quét {target_names} cho {len(analyzed_records)} video."

    org_summary: dict[str, list[str]] = {}
    org_stats: dict = {}
    if resolved_output_folder:
        org_summary = organize_videos_by_group(
            records=analyzed_records,
            output_base_dir=resolved_output_folder,
            mode=org_mode,
            group_fields=group_fields,
            stats_out=org_stats,
        )
        for rec in analyzed_records:
            if rec.get("id") and rec.get("organized_path"):
                update_video_organized_path(
                    video_id=rec["id"],
                    organized_path=rec["organized_path"],
                    source_path=rec["source_path"],
                )
        if org_stats.get("missing_files"):
            st.warning(
                f"⚠️ Không tìm thấy {len(org_stats['missing_files'])} file nguồn khi chia thư mục "
                f"(có thể file đã bị di chuyển hoặc đổi tên thư mục)."
            )
        if org_stats.get("errors"):
            errs.extend([f"❌ Lỗi chia thư mục `{e}`" for e in org_stats["errors"]])

    update_batch_report(
        batch_id=batch_id,
        overall_summary=overall_summary,
        group_report=report_dict or {},
        output_folder=resolved_output_folder,
        errors=errs,
    )

    st.session_state["last_batch_report"] = report_dict
    st.session_state["last_org_summary"] = org_summary
    st.session_state["last_records"] = analyzed_records

    prefix = "⏹️ Đã dừng! " if stopped_early else "Hoàn tất! "
    if has_insight:
        st.success(f"{prefix}Đã phân tích {len(analyzed_records)}/{total} video và chia thành {group_count} nhóm.")
    else:
        st.success(f"{prefix}Đã quét {len(analyzed_records)}/{total} video.")


def _render_analyzer_tab(
    provider: str,
    api_key: str,
    model: str,
    max_frames: int,
    max_duration_seconds: float | None = 90.0,
    max_workers: int = 4,
    max_rpm: int = 0,
) -> None:
    if st.session_state.pop("stop_and_finalize_btn", False):
        active_info = st.session_state.pop("active_batch_info", None)
        if active_info:
            scanned_records = list(reversed(query_videos(batch_id=active_info["batch_id"])))
            if scanned_records:
                _finalize_batch_after_scan(
                    batch_id=active_info["batch_id"],
                    analyzed_records=scanned_records,
                    total=active_info["total"],
                    provider=active_info["provider"],
                    api_key=api_key,
                    model=active_info["model"],
                    has_insight=active_info["has_insight"],
                    scan_targets=active_info["scan_targets"],
                    resolved_output_folder=active_info["resolved_output_folder"],
                    org_mode=active_info["org_mode"],
                    group_fields=active_info["group_fields"],
                    rate_limiter=RateLimiter(active_info.get("max_rpm", 0)),
                    stopped_early=True,
                )
            else:
                st.warning("⏹️ Đã dừng quét. Chưa có video nào hoàn tất phân tích ở đợt này.")

    scan_targets = _render_scan_mode_selector()
    has_insight = "insight" in scan_targets

    st.subheader("2. Chọn nguồn video cần phân tích")
    input_mode = st.radio(
        "Nguồn video",
        options=["Quét thư mục Local trên máy", "Upload file video trực tiếp"],
        horizontal=True,
    )

    video_paths: list[Path] = []
    source_folder_str = ""
    uploaded_files = []

    if input_mode == "Quét thư mục Local trên máy":
        col1, col2 = st.columns([4, 1])
        with col1:
            folder_input = st.text_input(
                "Đường dẫn thư mục chứa video spy",
                placeholder=r"Ví dụ: D:\SpyVideos\TikTok_Batch1",
            )
        with col2:
            recursive = st.checkbox("Quét cả thư mục con", value=False)

        if folder_input.strip():
            try:
                video_paths = scan_video_folder(folder_input.strip(), recursive=recursive)
                source_folder_str = str(Path(folder_input.strip()).expanduser().resolve())
                if video_paths:
                    skip_analyzed = st.checkbox(
                        "Bỏ qua video đã phân tích trước đó (theo tên file trong lịch sử)",
                        value=True,
                        key="skip_analyzed_videos",
                    )
                    if skip_analyzed:
                        done_names = list_analyzed_file_names()
                        remaining = [p for p in video_paths if p.name not in done_names]
                        skipped_count = len(video_paths) - len(remaining)
                        video_paths = remaining
                        if skipped_count > 0:
                            st.info(
                                f"Tìm thấy **{len(video_paths) + skipped_count}** video; "
                                f"đã bỏ qua **{skipped_count}** video có sẵn trong lịch sử, "
                                f"còn **{len(video_paths)}** video chưa quét."
                            )
                        else:
                            st.success(f"Tìm thấy **{len(video_paths)}** video trong thư mục.")
                    else:
                        st.success(f"Tìm thấy **{len(video_paths)}** video trong thư mục.")
                    if video_paths:
                        with st.expander("Xem danh sách file sẽ quét"):
                            st.write([p.name for p in video_paths])
                else:
                    st.warning("Không tìm thấy file video (.mp4, .mov, .mkv, .webm, .avi) trong thư mục này.")
            except FileNotFoundError as e:
                st.error(str(e))
    else:
        uploaded_files = st.file_uploader(
            "Kéo thả nhiều video vào đây",
            type=["mp4", "mov", "mkv", "webm", "avi"],
            accept_multiple_files=True,
        )
        if uploaded_files:
            st.success(f"Đã chọn **{len(uploaded_files)}** video để phân tích.")

    st.subheader("3. Cấu hình tự động chia thư mục sau phân tích")
    auto_organize = st.checkbox(
        "Tự động chia video vào các thư mục theo kết quả phân tích",
        value=True,
    )

    available_group_fields = [
        TARGET_TO_GROUP_FIELD[t]
        for t in ("insight", "voice", "text")
        if t in scan_targets
    ] or ["insight_group", "voice_language", "text_language"]

    default_out = (
        str(Path(source_folder_str) / "Sorted_Output")
        if source_folder_str
        else str(DATA_DIR / "sorted_output")
    )
    if st.session_state.get("_last_source_for_out") != source_folder_str:
        st.session_state["_last_source_for_out"] = source_folder_str
        st.session_state["analyze_output_folder"] = default_out

    col_o1, col_o2, col_o3, col_o4 = st.columns([2.5, 1.2, 1.2, 1.2])
    with col_o1:
        output_folder = st.text_input(
            "Thư mục đầu ra (sẽ tự tạo thư mục con)",
            key="analyze_output_folder",
            disabled=not auto_organize,
        )
    with col_o2:
        org_mode_label = st.selectbox(
            "Thao tác file",
            options=["Copy (Giữ file gốc)", "Move (Di chuyển file)"],
            disabled=not auto_organize,
        )
        org_mode = "move" if org_mode_label.startswith("Move") else "copy"
    with col_o3:
        level1_field = st.selectbox(
            "Thư mục cấp 1",
            options=available_group_fields,
            format_func=lambda x: FIELD_LABELS[x],
            disabled=not auto_organize,
        )
    with col_o4:
        level2_options = ["none"] + [f for f in available_group_fields if f != level1_field]
        level2_field = st.selectbox(
            "Thư mục cấp 2 (tùy chọn)",
            options=level2_options,
            format_func=lambda x: "Không chia cấp 2" if x == "none" else FIELD_LABELS[x],
            disabled=not auto_organize,
        )

    group_fields = [level1_field] + ([level2_field] if level2_field != "none" else [])

    batch_name = st.text_input(
        "Tên đợt phân tích (tùy chọn)",
        placeholder="Ví dụ: TikTok Mỹ Phẩm T12 - Lô 1",
        key="batch_name_input",
    )

    btn_label = "🚀 Bắt đầu phân tích & phân nhóm" if has_insight else "🚀 Bắt đầu quét video"
    start_btn = st.button(
        btn_label,
        type="primary",
        width="stretch",
        disabled=not scan_targets,
    )

    if start_btn:
        if not scan_targets:
            st.error("Vui lòng chọn ít nhất 1 mục cần quét.")
            return
        if not api_key:
            st.error("Vui lòng nhập API Key ở thanh bên trái trước khi chạy.")
            return
        if not model:
            st.error("Vui lòng chọn hoặc nhập tên Model.")
            return

        if input_mode == "Upload file video trực tiếp":
            if not uploaded_files:
                st.error("Vui lòng chọn ít nhất 1 video.")
                return
            batch_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            upload_dir = DATA_DIR / "uploads" / f"batch_{batch_stamp}"
            upload_dir.mkdir(parents=True, exist_ok=True)
            video_paths = []
            for uf in uploaded_files:
                target = upload_dir / uf.name
                with open(target, "wb") as f:
                    f.write(uf.getbuffer())
                video_paths.append(target)
            source_folder_str = str(upload_dir)

        if not video_paths:
            st.error("Chưa có video nào để phân tích.")
            return

        batch_id = create_batch(
            provider=provider,
            model=model,
            source_folder=source_folder_str,
            output_folder=output_folder if auto_organize else "",
            batch_name=batch_name,
        )

        resolved_output_folder = (output_folder.strip() or default_out) if auto_organize else ""
        st.session_state["active_batch_info"] = {
            "batch_id": batch_id,
            "provider": provider,
            "model": model,
            "has_insight": has_insight,
            "scan_targets": scan_targets,
            "resolved_output_folder": resolved_output_folder,
            "org_mode": org_mode,
            "group_fields": group_fields,
            "max_rpm": max_rpm,
            "total": len(video_paths),
        }

        st.button(
            "⏹️ Dừng & Phân loại các video đã quét",
            key="stop_and_finalize_btn",
            type="secondary",
        )

        progress = st.progress(0.0, text="Đang chuẩn bị...")
        step1_title = "Bước 1/2: Đang phân tích từng video..." if has_insight else "Đang quét từng video..."
        status_box = st.status(step1_title, expanded=True)
        analyzed_records: list[dict] = []
        errors: list[str] = []

        total = len(video_paths)
        worker_count = max(1, min(max_workers, total))
        rate_limiter = RateLimiter(max_rpm)
        rpm_note = f", giới hạn {max_rpm} RPM" if max_rpm > 0 else ""
        status_box.write(f"⚡ Đang xử lý {total} video ({worker_count} luồng song song{rpm_note})...")

        ordered_records: list[tuple[int, dict]] = []
        completed_count = 0
        stop_event = threading.Event()
        executor = ThreadPoolExecutor(max_workers=worker_count)
        try:
            future_to_item = {
                executor.submit(
                    analyze_single_video,
                    video_path=vp,
                    provider=provider,
                    api_key=api_key,
                    model=model,
                    max_frames=max_frames,
                    max_duration_seconds=max_duration_seconds,
                    scan_targets=scan_targets,
                    rate_limiter=rate_limiter,
                    stop_event=stop_event,
                ): (idx, vp)
                for idx, vp in enumerate(video_paths)
            }
            for future in as_completed(future_to_item):
                idx, vp = future_to_item[future]
                completed_count += 1
                progress.progress(
                    completed_count / total,
                    text=f"Đã xong {completed_count}/{total}: {vp.name}",
                )
                try:
                    res = future.result()
                    rec = res.model_dump()
                    rec["file_name"] = vp.name
                    rec["source_path"] = str(vp)
                    rec["organized_path"] = ""
                    rec["insight_group"] = ""
                    rec["provider"] = provider
                    rec["model"] = model
                    rec["id"] = save_video_result(batch_id, rec)
                    ordered_records.append((idx, rec))

                    summary_parts = [f"`{vp.name}`"]
                    if "voice" in scan_targets:
                        summary_parts.append(f"Voice: **{rec['voice_language']}**")
                    if "text" in scan_targets:
                        summary_parts.append(f"Text: **{rec['text_language']}**")
                    if "insight" in scan_targets:
                        summary_parts.append(rec["insight_summary"])
                    status_box.write("✅ " + " | ".join(summary_parts))
                except Exception as exc:
                    err_msg = f"❌ `{vp.name}` lỗi: {exc}"
                    errors.append(err_msg)
                    status_box.write(err_msg)
        finally:
            stop_event.set()
            executor.shutdown(wait=False, cancel_futures=True)

        st.session_state.pop("active_batch_info", None)
        ordered_records.sort(key=lambda pair: pair[0])
        analyzed_records = [rec for _, rec in ordered_records]

        if analyzed_records:
            if has_insight:
                progress.progress(0.95, text="Bước 2/2: AI đang tự chia nhóm theo insight thực tế...")
            _finalize_batch_after_scan(
                batch_id=batch_id,
                analyzed_records=analyzed_records,
                total=total,
                provider=provider,
                api_key=api_key,
                model=model,
                has_insight=has_insight,
                scan_targets=scan_targets,
                resolved_output_folder=resolved_output_folder,
                org_mode=org_mode,
                group_fields=group_fields,
                rate_limiter=rate_limiter,
                errors=errors,
                stopped_early=False,
            )
            progress.progress(1.0, text="Hoàn tất!")
            status_box.update(
                label=f"Hoàn tất! Đã xử lý {len(analyzed_records)}/{total} video.",
                state="complete",
                expanded=False,
            )
        else:
            update_batch_errors(batch_id, errors)
            progress.progress(1.0, text="Kết thúc.")
            status_box.update(label="Không có video nào phân tích thành công.", state="error")

        if errors:
            with st.expander(f"Có {len(errors)} video bị lỗi", expanded=False):
                for e in errors:
                    st.write(e)

    if st.session_state.get("last_batch_report"):
        st.divider()
        _render_batch_report(
            st.session_state["last_batch_report"],
            preview_state_key="analyzer_quick_preview",
            key_prefix="an_batch",
        )

    if st.session_state.get("last_records"):
        last_recs = st.session_state["last_records"]
        if any(r.get("voice_language") or r.get("text_language") for r in last_recs):
            st.subheader("🌐 Thống kê số lượng theo Ngôn ngữ")
            _render_language_breakdown(
                last_recs,
                preview_state_key="analyzer_quick_preview",
                key_prefix="an_lang",
            )

    if st.session_state.get("last_org_summary"):
        st.subheader("📁 Kết quả chia thư mục")
        org_sum = st.session_state["last_org_summary"]
        for folder_name, files in org_sum.items():
            st.write(f"- **{folder_name}/** ({len(files)} video)")

    if st.session_state.get("last_records"):
        st.subheader("📋 Danh sách kết quả đợt vừa chạy")
        df = pd.DataFrame(st.session_state["last_records"])
        display_cols = [
            "file_name",
            "insight_group",
            "voice_language",
            "text_language",
            "insight_summary",
            "organized_path",
        ]
        existing_cols = [
            c
            for c in display_cols
            if c in df.columns and (c in {"file_name", "organized_path"} or df[c].astype(str).str.strip().ne("").any())
        ]
        st.dataframe(df[existing_cols], width="stretch")
        _render_quick_video_preview(
            st.session_state["last_records"],
            state_key="analyzer_quick_preview",
        )


def _handle_delete_batches(batch_ids: list[int]) -> None:
    """Delete selected analysis batches and trigger a rerun with a status notice."""
    deleted_count = delete_batches(batch_ids)
    if deleted_count > 0:
        st.session_state["delete_batch_notice"] = f"Đã xoá {deleted_count} đợt phân tích khỏi lịch sử."
        st.session_state["reset_delete_widgets"] = True
        st.rerun()


def _render_library_tab(provider: str, api_key: str, model: str) -> None:
    st.subheader("📚 Thư viện Video đã phân tích & Bộ lọc")
    if st.session_state.pop("reset_delete_widgets", False):
        st.session_state.pop("library_selected_batch", None)
        st.session_state.pop("delete_batch_multiselect", None)
        st.session_state["delete_all_batches_toggle"] = False
        st.session_state["confirm_bulk_delete_batches"] = False
    if st.session_state.pop("reset_merge_widgets", False):
        st.session_state.pop("library_selected_batch", None)
        st.session_state.pop("merge_batch_multiselect", None)
        st.session_state.pop("merge_batch_name_input", None)

    if notice := st.session_state.pop("delete_batch_notice", None):
        st.success(notice, icon=":material/check_circle:")
    if merge_notice := st.session_state.pop("merge_batch_notice", None):
        st.success(merge_notice, icon=":material/check_circle:")

    batches = list_batches()

    col_f1, col_f2, col_f3, col_f4, col_f5 = st.columns(5)
    with col_f1:
        batch_options = {"Tất cả các đợt": None}
        for b in batches:
            batch_options[_format_batch_label(b)] = b["id"]
        selected_batch_label = st.selectbox(
            "Đợt phân tích",
            options=list(batch_options.keys()),
            key="library_selected_batch",
        )
        selected_batch_id = batch_options[selected_batch_label]

    all_videos = query_videos(batch_id=selected_batch_id)
    groups = sorted({v["insight_group"] for v in all_videos if v.get("insight_group")})
    voice_langs = sorted({v["voice_language"] for v in all_videos if v.get("voice_language")})
    text_langs = sorted({v["text_language"] for v in all_videos if v.get("text_language")})

    with col_f2:
        sel_group = st.selectbox("Nhóm Insight", options=["Tất cả"] + groups)
    with col_f3:
        sel_voice = st.selectbox("Ngôn ngữ Voice", options=["Tất cả"] + voice_langs)
    with col_f4:
        sel_text = st.selectbox("Ngôn ngữ Text", options=["Tất cả"] + text_langs)
    with col_f5:
        search_q = st.text_input("Tìm từ khóa", placeholder="tên file, insight...")

    if selected_batch_id is not None:
        batch_obj = next((b for b in batches if b["id"] == selected_batch_id), None)
        col_r1, col_r2 = st.columns([3, 1])
        with col_r2:
            if st.button("🔄 Phân nhóm lại đợt này bằng AI", use_container_width=True):
                if not api_key:
                    st.error("Vui lòng nhập API Key ở thanh bên trái.")
                elif not all_videos:
                    st.warning("Đợt này chưa có video nào.")
                else:
                    with st.spinner("AI đang đọc insight và chia lại nhóm..."):
                        new_report, group_err = group_videos_by_insight(
                            records=all_videos,
                            provider=provider,
                            api_key=api_key,
                            model=model,
                        )
                        if group_err:
                            st.error(f"Lỗi khi phân nhóm bằng AI: {group_err}")
                        else:
                            file_to_group = {
                                fn: grp.group_name
                                for grp in new_report.groups
                                for fn in grp.file_names
                            }
                            for rec in all_videos:
                                gname = file_to_group.get(rec["file_name"], "Nhóm khác")
                                update_video_insight_group(rec["id"], gname)
                            update_batch_report(
                                batch_id=selected_batch_id,
                                overall_summary=new_report.overall_summary,
                                group_report=new_report.model_dump(),
                            )
                            st.success(f"Đã chia lại thành {len(new_report.groups)} nhóm!")
                            st.rerun()
            with st.popover("Xoá đợt này", icon=":material/delete:", width="stretch"):
                st.warning(
                    f"Xoá **Đợt #{selected_batch_id}** và toàn bộ kết quả video của đợt này khỏi lịch sử? "
                    "(File video gốc trên ổ cứng sẽ không bị xoá.)"
                )
                if st.button(
                    "Xác nhận xoá",
                    type="primary",
                    icon=":material/delete_forever:",
                    key=f"confirm_delete_batch_{selected_batch_id}",
                    width="stretch",
                ):
                    _handle_delete_batches([selected_batch_id])
        with col_r1:
            if batch_obj:
                c_rn1, c_rn2 = st.columns([3, 1])
                with c_rn1:
                    new_bname = st.text_input(
                        "Tên đợt phân tích",
                        value=batch_obj.get("batch_name") or "",
                        placeholder="Nhập tên để dễ tìm lại đợt này...",
                        key=f"rename_batch_input_{selected_batch_id}",
                        label_visibility="collapsed",
                    )
                with c_rn2:
                    if st.button("✏️ Lưu tên đợt", key=f"save_batch_name_{selected_batch_id}", use_container_width=True):
                        update_batch_name(selected_batch_id, new_bname)
                        st.session_state.pop("library_selected_batch", None)
                        st.rerun()
            if batch_obj and batch_obj.get("group_report_json"):
                with st.expander("📊 Xem lại Các nhóm Insight của đợt này", expanded=False):
                    _render_batch_report(
                        json.loads(batch_obj["group_report_json"]),
                        preview_state_key="library_quick_preview",
                        key_prefix=f"lib_batch_{selected_batch_id}",
                    )
            if batch_obj and batch_obj.get("errors_json"):
                saved_errors = json.loads(batch_obj["errors_json"])
                if saved_errors:
                    with st.expander(f"⚠️ Xem lại {len(saved_errors)} lỗi của đợt này", expanded=False):
                        for err_item in saved_errors:
                            st.write(err_item)

    if len(batches) >= 2:
        with st.expander("🔗 Gộp nhiều đợt phân tích thành 1 đợt", icon=":material/merge:", expanded=False):
            merge_label_by_id = {
                b["id"]: _format_batch_label(b)
                for b in batches
            }
            merge_ids = st.multiselect(
                "Chọn từ 2 đợt trở lên để gộp chung",
                options=list(merge_label_by_id.keys()),
                format_func=lambda bid: merge_label_by_id[bid],
                key="merge_batch_multiselect",
            )
            merged_name = st.text_input(
                "Tên đợt sau khi gộp (tùy chọn)",
                placeholder="Ví dụ: TA106 - Đầy đủ",
                key="merge_batch_name_input",
            )
            auto_regroup_merge = st.checkbox(
                "Tự động chạy AI phân nhóm lại Insight ngay sau khi gộp",
                value=False,
                key="merge_auto_regroup_cb",
            )
            if st.button(
                f"🔗 Gộp {len(merge_ids)} đợt đã chọn" if len(merge_ids) >= 2 else "🔗 Gộp các đợt đã chọn",
                type="primary",
                disabled=len(merge_ids) < 2,
                key="merge_batches_btn",
            ):
                if auto_regroup_merge and not api_key:
                    st.error("Vui lòng nhập API Key ở thanh bên trái để AI phân nhóm lại, hoặc bỏ tích tùy chọn phân nhóm tự động.")
                else:
                    target_id, kept_cnt, dup_cnt = merge_batches(merge_ids, merged_name)
                    extra_msg = f" (đã loại {dup_cnt} video trùng tên)" if dup_cnt else ""
                    if auto_regroup_merge and api_key:
                        merged_videos = query_videos(batch_id=target_id)
                        if merged_videos:
                            with st.spinner("AI đang phân nhóm lại Insight cho đợt vừa gộp..."):
                                new_report, group_err = group_videos_by_insight(
                                    records=merged_videos,
                                    provider=provider,
                                    api_key=api_key,
                                    model=model,
                                )
                                if group_err:
                                    st.warning(f"Đã gộp thành Đợt #{target_id}, nhưng lỗi khi AI phân nhóm lại: {group_err}")
                                else:
                                    file_to_group = {
                                        fn: grp.group_name
                                        for grp in new_report.groups
                                        for fn in grp.file_names
                                    }
                                    for rec in merged_videos:
                                        gname = file_to_group.get(rec["file_name"], "Nhóm khác")
                                        update_video_insight_group(rec["id"], gname)
                                    update_batch_report(
                                        batch_id=target_id,
                                        overall_summary=new_report.overall_summary,
                                        group_report=new_report.model_dump(),
                                    )
                    st.session_state["merge_batch_notice"] = (
                        f"Đã gộp {len(merge_ids)} đợt thành **Đợt #{target_id}** với **{kept_cnt}** video{extra_msg}."
                    )
                    st.session_state["reset_merge_widgets"] = True
                    st.rerun()

    if batches:
        with st.expander("Quản lý & xoá các đợt phân tích", icon=":material/delete_sweep:", expanded=False):
            batch_label_by_id = {
                b["id"]: _format_batch_label(b)
                for b in batches
            }
            select_all = st.checkbox(
                f"Chọn tất cả ({len(batches)} đợt)",
                key="delete_all_batches_toggle",
            )
            if select_all:
                target_ids = list(batch_label_by_id.keys())
            else:
                target_ids = st.multiselect(
                    "Chọn các đợt cần xoá",
                    options=list(batch_label_by_id.keys()),
                    format_func=lambda bid: batch_label_by_id[bid],
                    key="delete_batch_multiselect",
                )

            st.caption("Lưu ý: Thao tác này chỉ xoá dữ liệu lịch sử phân tích trong cơ sở dữ liệu, không xoá file video gốc trên máy.")
            confirmed = st.checkbox(
                "Tôi xác nhận muốn xoá vĩnh viễn các đợt đã chọn",
                key="confirm_bulk_delete_batches",
            )
            if st.button(
                f"Xoá {len(target_ids)} đợt đã chọn" if target_ids else "Xoá các đợt đã chọn",
                type="primary",
                icon=":material/delete:",
                disabled=not (target_ids and confirmed),
                key="bulk_delete_batches_btn",
            ):
                _handle_delete_batches(target_ids)

    if all_videos:
        with st.expander("🌐 Xem số lượng theo Ngôn ngữ Voice & Text", expanded=False):
            _render_language_breakdown(
                all_videos,
                preview_state_key="library_quick_preview",
                key_prefix="lib_lang",
            )

    filtered = query_videos(
        batch_id=selected_batch_id,
        insight_group=sel_group,
        voice_language=sel_voice,
        text_language=sel_text,
        search_text=search_q,
    )

    st.write(f"Hiển thị **{len(filtered)}** video.")
    if not filtered:
        if st.session_state.get("library_quick_preview") and all_videos:
            _render_quick_video_preview(
                [],
                state_key="library_quick_preview",
                fallback_records=all_videos,
            )
        return

    df = pd.DataFrame(filtered)
    show_cols = [
        "id",
        "file_name",
        "insight_group",
        "voice_language",
        "text_language",
        "insight_summary",
    ]
    export_df = df[[c for c in show_cols if c in df.columns]]
    st.dataframe(export_df, width="stretch")

    col_e1, col_e2 = st.columns(2)
    with col_e1:
        csv_bytes = export_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇️ Tải CSV",
            data=csv_bytes,
            file_name="video_ads_insights.csv",
            mime="text/csv",
        )
    with col_e2:
        excel_buf = io.BytesIO()
        with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
            export_df.to_excel(writer, index=False, sheet_name="Insights")
        st.download_button(
            "⬇️ Tải Excel (.xlsx)",
            data=excel_buf.getvalue(),
            file_name="video_ads_insights.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    with st.expander("📁 Chia lại thư mục cho danh sách đang lọc"):
        reorg_dir = st.text_input(
            "Thư mục đích",
            value=str(DATA_DIR / "reorganized_output"),
            key="reorg_dir",
        )
        reorg_fallback_dir = st.text_input(
            "Thư mục nguồn hiện tại (nếu bạn đã đổi tên/di chuyển thư mục gốc)",
            placeholder=r"Ví dụ: C:\Users\ADMIN\Videos\TA023-Quran",
            key="reorg_fallback_dir",
        )
        reorg_field_options = ["insight_group", "voice_language", "text_language"]
        default_reorg_l1 = "insight_group"
        if not any((r.get("insight_group") or "").strip() for r in filtered):
            if any((r.get("voice_language") or "").strip() for r in filtered):
                default_reorg_l1 = "voice_language"
            elif any((r.get("text_language") or "").strip() for r in filtered):
                default_reorg_l1 = "text_language"

        col_rg1, col_rg2 = st.columns(2)
        with col_rg1:
            reorg_l1 = st.selectbox(
                "Thư mục cấp 1",
                options=reorg_field_options,
                index=reorg_field_options.index(default_reorg_l1),
                format_func=lambda x: FIELD_LABELS[x],
                key="reorg_l1",
            )
        with col_rg2:
            reorg_l2_opts = ["none"] + [f for f in reorg_field_options if f != reorg_l1]
            reorg_l2 = st.selectbox(
                "Thư mục cấp 2 (tùy chọn)",
                options=reorg_l2_opts,
                format_func=lambda x: "Không chia cấp 2" if x == "none" else FIELD_LABELS[x],
                key="reorg_l2",
            )
        reorg_fields = [reorg_l1] + ([reorg_l2] if reorg_l2 != "none" else [])

        col_btn_copy, col_btn_move = st.columns(2)
        with col_btn_copy:
            do_copy = st.button("📋 Copy các video đang lọc vào thư mục trên", use_container_width=True)
        with col_btn_move:
            do_move = st.button("📦 Di chuyển (Move) các video đang lọc vào thư mục trên", use_container_width=True)

        if do_copy or do_move:
            reorg_mode = "move" if do_move else "copy"
            action_verb = "di chuyển" if do_move else "copy"
            reorg_stats: dict = {}
            summary = organize_videos_by_group(
                records=filtered,
                output_base_dir=reorg_dir,
                mode=reorg_mode,
                group_fields=reorg_fields,
                fallback_source_dir=reorg_fallback_dir.strip() or None,
                stats_out=reorg_stats,
            )
            for rec in filtered:
                if rec.get("id") and rec.get("organized_path"):
                    update_video_organized_path(
                        rec["id"],
                        rec["organized_path"],
                        source_path=rec.get("source_path"),
                    )
            processed_cnt = reorg_stats.get("processed", 0)
            missing_list = reorg_stats.get("missing_files", [])
            org_errs = reorg_stats.get("errors", [])
            if processed_cnt > 0:
                st.success(f"Đã {action_verb} **{processed_cnt}** video vào `{reorg_dir}` ({len(summary)} thư mục nhánh).")
            else:
                st.warning(f"Không {action_verb} được video nào.")
            if missing_list:
                st.warning(
                    f"⚠️ Không tìm thấy **{len(missing_list)}** file gốc theo đường dẫn đã lưu. "
                    "Nếu bạn đã đổi tên hoặc di chuyển thư mục gốc, hãy điền đường dẫn mới vào ô "
                    "**Thư mục nguồn hiện tại** ở trên rồi bấm lại."
                )
            if org_errs:
                st.error(f"Lỗi khi {action_verb}: " + "; ".join(org_errs[:5]))

    _render_quick_video_preview(
        filtered,
        state_key="library_quick_preview",
        fallback_records=all_videos,
    )


def main() -> None:
    provider, api_key, model, max_frames, max_duration_seconds, max_workers, max_rpm, _max_rpd = _render_sidebar()
    tab_analyze, tab_library = st.tabs(["🚀 Phân tích & Chia thư mục", "📚 Thư viện & Lọc Insight"])
    with tab_analyze:
        _render_analyzer_tab(provider, api_key, model, max_frames, max_duration_seconds, max_workers, max_rpm)
    with tab_library:
        _render_library_tab(provider, api_key, model)


if __name__ == "__main__":
    main()
