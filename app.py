"""Streamlit web interface for the Hidden Gems & Pop-up Dining Finder."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from nlp_logic import (
    AnalysisResult,
    SpecialCategory,
    analyze_special_restaurants,
    compute_vibe_frequency_df,
    create_gemini_client,
    reverse_geocode_coords,
)


st.set_page_config(
    page_title="Hidden Gems & Pop-up Dining Finder",
    page_icon="🍲",
    layout="wide",
)


# ==========================================
# Caching Layer
# ==========================================
@st.cache_resource
def get_cached_gemini_client(api_key: str):
    """Cache the Gemini API client instance across Streamlit reruns."""
    return create_gemini_client(api_key)


@st.cache_data(ttl=3600)
def get_cached_area_name(lat: float, lon: float) -> str:
    """Cache reverse-geocoded neighborhood names for 1 hour."""
    return reverse_geocode_coords(lat, lon)


@st.cache_data
def load_csv_data(file_path: str) -> pd.DataFrame:
    """Load and cache local CSV data."""
    return pd.read_csv(file_path)


@st.cache_data(ttl=1800, show_spinner=False)
def run_cached_rag_nlp(
    _client,
    model_name: str,
    location_text: str,
    user_preference: str,
    selected_types_tuple: Tuple[str, ...],
    budget_level: str,
    num_results: int,
    coords: Optional[Tuple[float, float]],
) -> AnalysisResult:
    """Cache identical Geo-Web RAG + NLP queries for 30 minutes."""
    return analyze_special_restaurants(
        client=_client,
        model_name=model_name,
        location_text=location_text,
        user_preference=user_preference,
        selected_types=list(selected_types_tuple),
        budget_level=budget_level,
        num_results=num_results,
        coords=coords,
    )


def resolve_api_key() -> str:
    """Retrieve GEMINI_API_KEY silently from Streamlit Secrets."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return ""


api_key = resolve_api_key()

# ==========================================
# Sidebar: Author Info, Model Config & CSV I/O
# ==========================================
with st.sidebar:
    st.header("ผู้จัดทำ")
    with st.container(border=True):
        st.markdown(
            f"**ชื่อ:** ปรมัตถ์ อภิรติกุล  \n**รหัสนิสิต:** 6980026822  \n**รายวิชา:** Programming for NLP"
        )

    st.divider()
    st.header("⚙️ ตั้งค่าการประมวลผล")

    if not api_key:
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            help="กรอกคีย์เมื่อยังไม่ได้กำหนดค่า GEMINI_API_KEY ในระบบ Secrets",
        )

    preset_model = st.selectbox(
        "เลือกรุ่นโมเดล Gemini",
        options=[
            "gemini-3.5-flash-lite",
            "gemini-3.6-flash",
            "gemini-3.1-flash-lite",
            "gemini-4-hydrogen",
            "ระบุชื่อโมเดลเอง...",
        ],
        index=0,
    )
    if preset_model == "ระบุชื่อโมเดลเอง...":
        model_name = st.text_input("รหัสโมเดล (Model ID)", value="gemini-3.5-flash-lite").strip()
    else:
        model_name = preset_model

    num_results = st.slider("จำนวนร้านสูงสุดในผลลัพธ์", min_value=3, max_value=10, value=5)

    st.divider()
    st.header("📂 ข้อมูลตัวอย่าง / นำเข้า CSV")
    sample_path = Path("data/sample_results.csv")
    if sample_path.exists():
        if st.button("แสดงตัวอย่างผลลัพธ์", use_container_width=True):
            sample_df = load_csv_data(str(sample_path))
            st.session_state["result_df"] = sample_df
            st.session_state["intent_summary"] = (
                "ตัวอย่างการวิเคราะห์: ผู้ใช้มองหาร้านอาหารไทยตำรับดั้งเดิม ร้านคราฟต์เฉพาะทาง "
                "หรือบูธเทศกาลในย่านบรรทัดทอง-สามย่าน รสชาติไม่เผ็ดจัดสำหรับรับรองเพื่อนต่างชาติ"
            )
            st.session_state["grounding_sources"] = []
            st.session_state["raw_grounded_text"] = "แสดงผลจากชุดข้อมูลตัวอย่าง (data/sample_results.csv)"
            st.session_state["filtered_chain_count"] = 0
            st.session_state["verified_ratio"] = 100.0

    uploaded_csv = st.file_uploader("อัปโหลดไฟล์ผลลัพธ์ (.csv)", type=["csv"])
    if uploaded_csv is not None:
        try:
            up_df = pd.read_csv(uploaded_csv)
            st.session_state["result_df"] = up_df
            st.session_state["intent_summary"] = f"แสดงผลข้อมูลจากไฟล์ที่อัปโหลด: {uploaded_csv.name}"
            st.session_state["grounding_sources"] = []
            st.session_state["raw_grounded_text"] = ""
            st.session_state["filtered_chain_count"] = 0
            st.session_state["verified_ratio"] = 100.0
        except Exception as csv_err:
            st.error(f"ไม่สามารถอ่านไฟล์ CSV ได้: {csv_err}")


# ==========================================
# Main Header & User Input Section
# ==========================================
st.title("วงนอก : ระบบค้นหาและสกัดข้อมูลร้านอาหารที่ไม่จำเจ")
st.caption(
    f"เหตุเกิดจากความเอือม เมื่อค้นแล้วเจอแต่ร้านเดิม ๆ ที่หาได้ทั่วไทย"
)

col_loc, col_pref = st.columns(2, gap="large")
active_coords: Optional[Tuple[float, float]] = None

with col_loc:
    with st.container(border=True):
        st.subheader("1. พิกัดหรือบริเวณของผู้ใช้งาน 📍")
        loc_mode = st.radio(
            "วิธีระบุตำแหน่ง",
            options=["พิมพ์ชื่อย่าน / สถานที่", "ระบุพิกัด Latitude / Longitude"],
            horizontal=True,
        )

        if loc_mode == "พิมพ์ชื่อย่าน / สถานที่":
            location_query = st.text_input(
                "ชื่อย่าน ถนน สถานีรถไฟฟ้า หรือสถานที่จัดงาน",
                value="บรรทัดทอง สามย่าน กรุงเทพ",
                placeholder="เช่น อารีย์, ทรงวาด, นิมมาน เชียงใหม่",
            )
        else:
            c_lat, c_lon = st.columns(2)
            with c_lat:
                lat = st.number_input("ละติจูด (Latitude)", value=13.74420, format="%.5f", step=0.001)
            with c_lon:
                lon = st.number_input("ลองจิจูด (Longitude)", value=100.52310, format="%.5f", step=0.001)

            active_coords = (lat, lon)
            st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}), zoom=14)
            area_name = get_cached_area_name(lat, lon)
            st.caption(f"📌 ย่านที่ตรวจพบจากพิกัด: {area_name}")

            landmark_hint = st.text_input(
                "เงื่อนไขระยะทางเพิ่มเติม (ถ้ามี)",
                placeholder="เช่น เดินจากพิกัดไม่เกิน 500 เมตร",
            )
            location_query = f"{area_name} {landmark_hint}".strip()

with col_pref:
    with st.container(border=True):
        st.subheader("2. บรรยายความต้องการ (Free-text NLP) 💬")
        user_preference = st.text_area(
            "พิมพ์บรรยายรสชาติ โอกาสพิเศษ บรรยากาศ หรือข้อจำกัดอาหารแบบภาษาธรรมชาติ",
            value=(
                "อยากได้ร้านอาหารที่มีเอกลักษณ์เฉพาะตัว จะเป็นแนวบ้าน ๆ หรือสตรีทฟู้ดระดับตำนานก็ได้ "
                "เน้นเมนูหาทานยาก ไม่เอาร้านเชนในห้าง รสชาติไม่เผ็ดจัดเกินไป "
                "เผื่อพาเพื่อนต่างชาติไปลองเปิดประสบการณ์ใหม่ ๆ"
            ),
            height=125,
        )

        category_options = [cat.value for cat in SpecialCategory]
        selected_types = st.multiselect(
            "ประเภทร้านที่สนใจ",
            options=category_options,
            default=[
                SpecialCategory.HIDDEN_GEM.value,
                SpecialCategory.SPECIALTY.value,
                SpecialCategory.POPUP_FESTIVAL.value,
            ],
        )

        budget_level = st.select_slider(
            "งบประมาณต่อคน",
            options=[
                "ประหยัด (< 150 บาท)",
                "ปานกลาง (150 - 500 บาท)",
                "มื้อพิเศษ (500 - 1,200 บาท)",
                "ไม่จำกัดงบประมาณ",
            ],
            value="ปานกลาง (150 - 500 บาท)",
        )

run_btn = st.button(
    "🔍 ค้นหาร้านอาหารและวิเคราะห์ด้วย NLP",
    type="primary",
    use_container_width=True,
)

if run_btn:
    if not api_key:
        st.error("ไม่พบค่า GEMINI_API_KEY")
    elif not location_query.strip() or not user_preference.strip():
        st.warning("กรุณาระบุพิกัด/สถานที่ และบรรยายความต้องการให้ครบถ้วน")
    else:
        with st.spinner("กำลังรวบรวมข้อมูลพิกัดร้านและรีวิวในพื้นที่ พร้อมสกัดผลวิเคราะห์ด้วย NLP..."):
            try:
                client = get_cached_gemini_client(api_key)
                result = run_cached_rag_nlp(
                    _client=client,
                    model_name=model_name,
                    location_text=location_query,
                    user_preference=user_preference,
                    selected_types_tuple=tuple(selected_types),
                    budget_level=budget_level,
                    num_results=num_results,
                    coords=active_coords,
                )
                st.session_state["result_df"] = result.dataframe
                st.session_state["intent_summary"] = result.user_intent_summary
                st.session_state["grounding_sources"] = result.sources
                st.session_state["raw_grounded_text"] = result.grounded_raw_text
                st.session_state["filtered_chain_count"] = result.filtered_chain_count
                st.session_state["verified_ratio"] = result.verified_ratio
            except ValidationError as val_err:
                st.error(f"โครงสร้างข้อมูล JSON ไม่ตรงตาม Schema: {val_err}")
            except Exception as api_err:
                st.error(f"เกิดข้อผิดพลาดระหว่างประมวลผล: {api_err}")


# ==========================================
# Dashboard Display: Metrics, Tabs, Charts & Diagnostics
# ==========================================
if "result_df" in st.session_state:
    df: pd.DataFrame = st.session_state["result_df"]
    st.divider()
    st.header("📊 ผลการสกัดและวิเคราะห์ร้านอาหาร")

    if st.session_state.get("intent_summary"):
        st.info(f"**🧠 NLP Semantic Intent Summary:** {st.session_state['intent_summary']}")

    if df.empty:
        st.warning("ไม่พบร้านอาหารที่ผ่านเกณฑ์ในบริเวณนี้ ลองปรับคำค้นหาหรือขยายบริเวณดูอีกครั้ง")
    else:
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            all_cats = df["หมวดความพิเศษ"].dropna().unique().tolist()
            chosen_cats = st.multiselect("กรองตามหมวดความพิเศษ", options=all_cats, default=all_cats)
        with f_col2:
            min_score = st.slider("กรองคะแนนความตรงใจขั้นต่ำ (%)", 0, 100, 50)

        filtered_df = df[
            (df["หมวดความพิเศษ"].isin(chosen_cats))
            & (df["คะแนนความตรงใจ (%)"] >= min_score)
        ].reset_index(drop=True)

        avg_match = round(filtered_df["คะแนนความตรงใจ (%)"].mean(), 1) if not filtered_df.empty else 0.0
        avg_unique = round(filtered_df["ความมีเอกลักษณ์ (เต็ม 10)"].mean(), 1) if not filtered_df.empty else 0.0
        if not filtered_df.empty and "สถานะยืนยันข้อมูล" in filtered_df.columns:
            verified_pct = round(
                filtered_df["สถานะยืนยันข้อมูล"].astype(str).str.startswith("✅").mean() * 100, 1
            )
        else:
            verified_pct = st.session_state.get("verified_ratio", 0.0)

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            with st.container(border=True):
                st.metric("จำนวนร้านที่คัดได้", f"{len(filtered_df)} ร้าน")
        with m2:
            with st.container(border=True):
                st.metric("ความตรงใจเฉลี่ย", f"{avg_match}%")
        with m3:
            with st.container(border=True):
                st.metric("ความมีเอกลักษณ์เฉลี่ย", f"{avg_unique} / 10")
        with m4:
            with st.container(border=True):
                st.metric("อัตรายืนยันแหล่งข้อมูล", f"{verified_pct}%")

        tab_table, tab_chart, tab_diag = st.tabs(
            [
                "📋 ตารางวิเคราะห์เชิงลึก (Table)",
                "📊 กราฟคะแนน & สถิติคำศัพท์ (Charts)",
                "🔬 ตรวจสอบคลัง RAG & แหล่งอ้างอิง (NLP Diagnostics)",
            ]
        )

        with tab_table:
            col_cfg = {
                "คะแนนความตรงใจ (%)": st.column_config.ProgressColumn(
                    "คะแนนความตรงใจ (%)",
                    min_value=0,
                    max_value=100,
                    format="%d%%",
                ),
                "ความมีเอกลักษณ์ (เต็ม 10)": st.column_config.NumberColumn(
                    "ความมีเอกลักษณ์",
                    format="⭐ %d/10",
                ),
            }
            if "ความซ้อนทับข้อมูลค้นหา (%)" in filtered_df.columns:
                col_cfg["ความซ้อนทับข้อมูลค้นหา (%)"] = st.column_config.ProgressColumn(
                    "RAG Overlap (%)",
                    min_value=0,
                    max_value=100,
                    format="%d%%",
                )

            st.dataframe(filtered_df, use_container_width=True, column_config=col_cfg)

            csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                label="📥 ดาวน์โหลดตารางผลลัพธ์เป็นไฟล์ CSV",
                data=csv_bytes,
                file_name=f"special_restaurants_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
            )

        with tab_chart:
            if not filtered_df.empty:
                c_chart1, c_chart2 = st.columns(2)
                with c_chart1:
                    st.subheader("เปรียบเทียบคะแนนความตรงใจ (%)")
                    st.bar_chart(filtered_df.set_index("ชื่อร้าน")[["คะแนนความตรงใจ (%)"]])
                with c_chart2:
                    st.subheader("เปรียบเทียบคะแนนความมีเอกลักษณ์ (เต็ม 10)")
                    st.bar_chart(filtered_df.set_index("ชื่อร้าน")[["ความมีเอกลักษณ์ (เต็ม 10)"]])

                st.divider()
                st.subheader("🏷️ ความถี่คีย์เวิร์ดอัตลักษณ์ร้าน (Lexical Vibe Tag Frequency)")
                vibe_freq_df = compute_vibe_frequency_df(filtered_df)
                if not vibe_freq_df.empty:
                    st.bar_chart(vibe_freq_df.set_index("คีย์เวิร์ด (Vibe Tag)"))
                else:
                    st.caption("ไม่มีข้อมูลคีย์เวิร์ดสำหรับสร้างกราฟความถี่")

        with tab_diag:
            st.subheader("🛡️ รายงานการตรวจสอบหลังประมวลผล (Post-Processing Guardrails)")
            intercepted = st.session_state.get("filtered_chain_count", 0)
            st.markdown(
                f"- **Single-Pass Structured Extraction:** ประมวลผลสกัดโครงสร้างความหมายหลายมิติด้วย Pydantic Schema ในรอบเดียว\n"
                f"- **Deterministic Chain Filter:** คัดกรองร้านเชน/แฟรนไชส์ด้วย Regex & Lexicon ออกเพิ่มจำนวน **{intercepted} ร้าน**\n"
                f"- **RAG Faithfulness Verification:** วัดการซ้อนทับระดับตัวอักษร (Character 3-gram Containment) "
                f"หลังทำ Unicode NFC Normalization เทียบกับคลังข้อมูลจาก OpenStreetMap และ Web Metasearch"
            )

            st.markdown("### 🌐 ลิงก์แหล่งข้อมูลอ้างอิงจากเว็บและแผนที่จริง")
            sources = st.session_state.get("grounding_sources", [])
            if sources:
                for idx, src in enumerate(sources, start=1):
                    st.markdown(f"{idx}. [{src['title']}]({src['uri']})")
            else:
                st.caption("กำลังแสดงผลจากโหมดข้อมูลตัวอย่าง หรือไม่มีลิงก์แยกย่อยในรอบนี้")

            if st.session_state.get("raw_grounded_text"):
                with st.expander("📄 เปิดดูคลังข้อความจริงที่ดึงได้จาก Python RAG (Retrieved Corpus)"):
                    st.text(st.session_state["raw_grounded_text"])