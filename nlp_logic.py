"""Python Geo-Web RAG + Hybrid NLP pipeline for discovering special restaurants.

Solves Gemini 3+ Free Tier Search Grounding 429 restrictions by performing
independent retrieval in Python BEFORE calling Gemini once for structured NLP:
1. Geo-POI Retrieval via OpenStreetMap Nominatim & Overpass API (real local places).
2. Web Review & Festival Retrieval via DDGS metasearch (real articles & pop-up news).
3. Single-call Gemini Structured Output (Pydantic Schema) + Regex Chain Guardrail
   + Character 3-gram Faithfulness Verification against the retrieved corpus.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

# ==========================================
# 1. Constants & Deterministic Chain Guardrails
# ==========================================
EN_CHAIN_REGEX = re.compile(
    r"\b("
    r"mk|kfc|mcdonald|burger\s*king|starbucks|yayoi|fuji|sizzler|bonchon|"
    r"swensen|sukishi|haidilao|oishi|hachiban|subway|sushiro|katsuya|"
    r"yoshinoya|coco\s*ichibanya|pizza\s*hut|pizza\s*company|domino|"
    r"bar\s*b\s*q\s*plaza|shabushi|pepper\s*lunch|santa\s*fe|chester|"
    r"texas\s*chicken|cafe\s*amazon|after\s*you|taco\s*bell|momo\s*paradise|"
    r"7-eleven|lawson|dairy\s*queen|krispy\s*kreme|mister\s*donut|dunkin"
    r")\b",
    flags=re.IGNORECASE,
)

TH_CHAIN_KEYWORDS: Tuple[str, ...] = (
    "เอ็มเค",
    "เคเอฟซี",
    "แมคโดนัลด์",
    "เบอร์เกอร์คิง",
    "สตาร์บัคส์",
    "ยาโยอิ",
    "ฟูจิเรสเตอรองท์",
    "ซิซซ์เลอร์",
    "บอนชอน",
    "สเวนเซ่นส์",
    "ซูกิชิ",
    "ไห่ตี้เหลา",
    "โออิชิ",
    "ฮะจิบัง",
    "ซับเวย์",
    "ซูชิโร่",
    "คัตสึยะ",
    "โยชิโนยะ",
    "เดอะพิซซ่าคอมปะนี",
    "พิซซ่าฮัท",
    "บาร์บีคิวพลาซ่า",
    "ชาบูชิ",
    "เปปเปอร์ลันช์",
    "ซานตาเฟ่",
    "เชสเตอร์",
    "คาเฟ่อเมซอน",
    "พันธุ์ไทย",
    "อาฟเตอร์ยู",
    "ดังกิ้น",
    "มิสเตอร์โดนัท",
    "แดรี่ควีน",
)

GENERIC_SHOP_PREFIXES = re.compile(r"^(ร้านอาหาร|ร้าน|ครัว|บูธ|ภัตตาคาร)\s*")

RAG_NLP_PROMPT_TEMPLATE = """
วันที่ปัจจุบัน: {today_str}
คุณคือผู้เชี่ยวชาญด้าน Natural Language Processing (NLP) และการคัดสรรร้านอาหารพิเศษ
ด้านล่างนี้คือคลังข้อมูลจริงที่ดึงมาจากแผนที่ OpenStreetMap และบทความรีวิวบนเว็บสำหรับบริเวณ "{location_text}"

[ความต้องการของผู้ใช้ (User Preference)]
"{user_preference}"
- ประเภทร้านพิเศษที่สนใจ: {types_str}
- งบประมาณต่อคน: {budget_level}

[คลังข้อมูลร้านอาหารและรีวิวจริงที่ค้นพบ (Retrieved RAG Corpus)]
{retrieved_corpus}

คำสั่งการประมวลผล NLP:
1. Semantic Intent Parsing: สรุปเป้าหมายและเงื่อนไขแฝงของผู้ใช้ลงใน `user_intent_summary`
2. Grounded Non-Chain Selection: เลือกร้านอาหารที่มีเอกลักษณ์ ไม่ใช่ร้านเชนใหญ่ และสอดคล้องกับความต้องการของผู้ใช้มากที่สุดจากคลังข้อมูลด้านบน จำนวนไม่เกิน {num_results} ร้าน (ห้ามแต่งชื่อร้านที่ไม่มีอยู่จริงขึ้นมาเอง)
3. Temporal Event Verification (สำคัญมากสำหรับ Pop-up / เทศกาลชั่วคราว): ตรวจสอบวันที่หรือเดือนของงานเทศกาลในคลังข้อมูลเทียบกับวันที่ปัจจุบัน ({today_str}) เสมอ หากพบว่าเป็นงานอีเวนต์ที่วันสิ้นสุดผ่านพ้นไปแล้ว ห้ามนำมาแนะนำเด็ดขาด ให้คัดเลือกร้านลับ ร้านเฉพาะทาง หรือตลาดนัดที่ยังเปิดดำเนินการอยู่ในปัจจุบันแทน
4. Aspect-Based Sentiment Analysis (ABSA): สกัดจุดเด่นเชิงบวก (`positive_sentiment`) และข้อควรระวังหรือคำแนะนำ (`caveats_and_tips`) จากข้อมูลรีวิวและบริบทร้าน
5. Vibe Tagging & Cross-Lingual Pitch: สกัดคีย์เวิร์ดบรรยากาศ 3-4 คำคั่นด้วยจุลภาคใน `vibe_tags` และเขียนคำชวนเพื่อนต่างชาติเป็นภาษาอังกฤษ 1-2 ประโยคใน `english_pitch`
""".strip()


# ==========================================
# 2. Strict Pydantic Models & Result Container
# ==========================================
class SpecialCategory(str, Enum):
    """Controlled taxonomy for special restaurant types."""

    HIDDEN_GEM = "Hidden Gem"
    SPECIALTY = "Specialty / เอกลักษณ์เฉพาะทาง"
    RARE_RECIPE = "ตำรับหาทานยาก"
    POPUP_FESTIVAL = "Pop-up / เทศกาลชั่วคราว"


class SpecialRestaurantItem(BaseModel):
    """Structured NLP representation for a single special restaurant."""

    restaurant_name: str = Field(description="ชื่อร้านอาหารตามที่ปรากฏในคลังข้อมูล")
    special_category: SpecialCategory = Field(description="หมวดความพิเศษของร้าน")
    location_detail: str = Field(description="ย่าน ถนน ซอย หรือสถานที่ตั้ง")
    uniqueness_score: int = Field(description="คะแนนความมีเอกลักษณ์ไร้เชน (1 ถึง 10)")
    preference_match_score: int = Field(description="คะแนนความสอดคล้องกับความต้องการผู้ใช้ (0 ถึง 100)")
    signature_dishes: str = Field(description="เมนูเด็ดหรือประเภทอาหารเด่นที่สกัดได้")
    vibe_tags: str = Field(description="คีย์เวิร์ดบรรยากาศ 3-4 คำ คั่นด้วยจุลภาค เช่น โฮมมี่, ลับในซอย, เตาถ่าน")
    positive_sentiment: str = Field(description="สรุปจุดเด่นเชิงบวกด้านรสชาติ วัตถุดิบ หรือบรรยากาศ")
    caveats_and_tips: str = Field(description="ข้อควรระวังหรือคำแนะนำ เช่น เวลาเปิดทำการ ที่จอดรถ หรือช่วงเทศกาล")
    match_reasoning: str = Field(description="เหตุผลเชิงวิเคราะห์ว่าร้านนี้ตรงกับความต้องการของผู้ใช้อย่างไร")
    english_pitch: str = Field(description="คำแนะนำร้านสั้นๆ ภาษาอังกฤษ 1-2 ประโยคสำหรับชาวต่างชาติ")

    @field_validator("special_category", mode="before")
    @classmethod
    def normalize_category(cls, value: Any) -> SpecialCategory:
        """Map LLM category strings safely onto SpecialCategory Enum."""
        if isinstance(value, SpecialCategory):
            return value
        text = str(value or "").strip()
        lower = text.lower()
        if "pop" in lower or "เทศกาล" in text or "ชั่วคราว" in text or "บูธ" in text:
            return SpecialCategory.POPUP_FESTIVAL
        if "ตำรับ" in text or "หาทานยาก" in text or "โบราณ" in text or "ท้องถิ่น" in text:
            return SpecialCategory.RARE_RECIPE
        if "specialty" in lower or "เอกลักษณ์" in text or "artisan" in lower or "เฉพาะทาง" in text:
            return SpecialCategory.SPECIALTY
        return SpecialCategory.HIDDEN_GEM

    @field_validator("uniqueness_score", mode="before")
    @classmethod
    def clamp_uniqueness(cls, value: Any) -> int:
        digits = re.findall(r"\d+", str(value))
        num = int(digits[0]) if digits else 8
        return max(1, min(10, num))

    @field_validator("preference_match_score", mode="before")
    @classmethod
    def clamp_match_score(cls, value: Any) -> int:
        digits = re.findall(r"\d+", str(value))
        num = int(digits[0]) if digits else 80
        return max(0, min(100, num))


class RestaurantNLPReport(BaseModel):
    """Top-level structured output returned by Gemini."""

    user_intent_summary: str = Field(description="สรุปการตีความความต้องการและเงื่อนไขแฝงของผู้ใช้")
    restaurants: List[SpecialRestaurantItem] = Field(description="รายการร้านอาหารพิเศษที่คัดเลือกแล้ว")


@dataclass(frozen=True)
class AnalysisResult:
    """Immutable container holding processed NLP outputs and diagnostic metrics."""

    dataframe: pd.DataFrame
    user_intent_summary: str
    sources: List[Dict[str, str]]
    grounded_raw_text: str
    filtered_chain_count: int
    verified_ratio: float
    api_calls_used: int = 1


# ==========================================
# 3. Text Normalization, Guardrails & Faithfulness
# ==========================================
def normalize_thai_english_text(text: str) -> str:
    """Normalize Thai/English text using Unicode NFC and strip punctuation/whitespace."""
    nfc_text = unicodedata.normalize("NFC", text or "").lower()
    return re.sub(r"[^\u0E00-\u0E7Fa-z0-9]", "", nfc_text)


def is_chain_restaurant(restaurant_name: str) -> bool:
    """Deterministically detect mainstream chain/franchise restaurants via Regex & Lexicon."""
    nfc_name = unicodedata.normalize("NFC", restaurant_name or "")
    if EN_CHAIN_REGEX.search(nfc_name):
        return True

    compact_name = normalize_thai_english_text(nfc_name)
    return any(normalize_thai_english_text(keyword) in compact_name for keyword in TH_CHAIN_KEYWORDS)


def verify_grounding_faithfulness(
    restaurant_name: str,
    grounded_corpus: str,
    ngram_size: int = 3,
    threshold_pct: int = 65,
) -> Tuple[bool, int]:
    """Verify entity faithfulness against the external Python RAG corpus via 3-gram overlap."""
    if not restaurant_name or not grounded_corpus:
        return False, 0

    core_name = re.sub(r"\(.*?\)", "", restaurant_name).strip()
    core_name = GENERIC_SHOP_PREFIXES.sub("", core_name).strip()

    clean_name = normalize_thai_english_text(core_name) or normalize_thai_english_text(restaurant_name)
    clean_corpus = normalize_thai_english_text(grounded_corpus)

    if not clean_name or not clean_corpus:
        return False, 0

    if clean_name in clean_corpus:
        return True, 100

    n = min(ngram_size, len(clean_name))
    ngrams = {clean_name[i : i + n] for i in range(len(clean_name) - n + 1)}
    if not ngrams:
        return False, 0

    matched_count = sum(1 for gram in ngrams if gram in clean_corpus)
    overlap_pct = round((matched_count / len(ngrams)) * 100)
    return overlap_pct >= threshold_pct, overlap_pct


def compute_vibe_frequency_df(df: pd.DataFrame) -> pd.DataFrame:
    """Tokenize and aggregate Vibe Tags frequency across recommended restaurants."""
    if df.empty or "Vibe Tags" not in df.columns:
        return pd.DataFrame(columns=["คีย์เวิร์ด (Vibe Tag)", "ความถี่ (ร้าน)"])

    tag_counter: Counter[str] = Counter()
    for raw_tags in df["Vibe Tags"].dropna().astype(str):
        tokens = [
            unicodedata.normalize("NFC", tok).strip()
            for tok in re.split(r"[,،;|/]+", raw_tags)
            if tok.strip()
        ]
        tag_counter.update(tokens)

    freq_rows = [
        {"คีย์เวิร์ด (Vibe Tag)": tag, "ความถี่ (ร้าน)": count}
        for tag, count in tag_counter.most_common(12)
    ]
    return pd.DataFrame(freq_rows)


# ==========================================
# 4. External Python Retrieval (OpenStreetMap + DDGS Web Search)
# ==========================================
def create_gemini_client(api_key: str) -> genai.Client:
    """Instantiate a Google GenAI SDK client."""
    return genai.Client(api_key=api_key)


def reverse_geocode_coords(lat: float, lon: float) -> str:
    """Resolve latitude/longitude into a Thai neighborhood name via OpenStreetMap Nominatim."""
    try:
        params = urlencode(
            {"format": "jsonv2", "lat": lat, "lon": lon, "accept-language": "th"}
        )
        url = f"https://nominatim.openstreetmap.org/reverse?{params}"
        req = Request(url, headers={"User-Agent": "GraduateNLPProjectPA4/3.0"})
        with urlopen(req, timeout=6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data.get("display_name", f"{lat:.5f}, {lon:.5f}")
    except Exception as exc:
        logger.warning("Reverse geocoding failed: %s", exc)
        return f"{lat:.5f}, {lon:.5f}"


def forward_geocode_place(place_query: str) -> Optional[Tuple[float, float]]:
    """Convert a neighborhood/place string into (lat, lon) via OpenStreetMap Nominatim."""
    candidates = [place_query.strip()]
    cleaned = re.sub(r"[-–—/|]+", " ", place_query).strip()
    if cleaned and cleaned not in candidates:
        candidates.append(cleaned)
    first_token = cleaned.split()[0] if cleaned.split() else ""
    if first_token and f"{first_token} ประเทศไทย" not in candidates:
        candidates.append(f"{first_token} ประเทศไทย")

    for query in candidates:
        try:
            params = urlencode(
                {"q": query, "format": "jsonv2", "limit": 1, "accept-language": "th"}
            )
            url = f"https://nominatim.openstreetmap.org/search?{params}"
            req = Request(url, headers={"User-Agent": "GraduateNLPProjectPA4/3.0"})
            with urlopen(req, timeout=6) as resp:
                items = json.loads(resp.read().decode("utf-8"))
                if items:
                    return float(items[0]["lat"]), float(items[0]["lon"])
        except Exception as exc:
            logger.warning("Forward geocoding attempt failed for '%s': %s", query, exc)
    return None


def fetch_osm_local_pois(
    lat: float,
    lon: float,
    radius_m: int = 1200,
    max_pois: int = 28,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Query OpenStreetMap Overpass API for real non-chain local dining spots around (lat, lon)."""
    overpass_ql = f"""
    [out:json][timeout:10];
    (
      node["amenity"~"restaurant|cafe"](around:{radius_m},{lat},{lon});
      way["amenity"~"restaurant|cafe"](around:{radius_m},{lat},{lon});
    );
    out center 80;
    """
    poi_lines: List[str] = []
    sources: List[Dict[str, str]] = []
    seen_names = set()

    try:
        payload = urlencode({"data": overpass_ql}).encode("utf-8")
        req = Request(
            "https://overpass-api.de/api/interpreter",
            data=payload,
            headers={"User-Agent": "GraduateNLPProjectPA4/3.0"},
        )
        with urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        for elem in data.get("elements", []):
            tags = elem.get("tags", {})
            name = (tags.get("name:th") or tags.get("name") or tags.get("name:en") or "").strip()
            if not name or is_chain_restaurant(name) or tags.get("brand:wikidata"):
                continue

            norm_key = normalize_thai_english_text(name)
            if not norm_key or norm_key in seen_names:
                continue
            seen_names.add(norm_key)

            cuisine = tags.get("cuisine", "ไม่ระบุประเภท")
            street = tags.get("addr:street") or tags.get("addr:subdistrict") or ""
            hours = tags.get("opening_hours", "")
            desc = tags.get("description") or tags.get("note") or ""
            website = tags.get("website") or tags.get("contact:facebook") or ""

            detail_parts = [f"ประเภท: {cuisine}"]
            if street:
                detail_parts.append(f"ถนน/ย่าน: {street}")
            if hours:
                detail_parts.append(f"เวลาเปิด: {hours}")
            if desc:
                detail_parts.append(f"รายละเอียด: {desc}")

            poi_lines.append(f"- {name} ({' | '.join(detail_parts)})")
            if website and website.startswith("http") and len(sources) < 5:
                sources.append({"title": f"OSM: {name}", "uri": website})

            if len(poi_lines) >= max_pois:
                break

        if poi_lines:
            osm_url = f"https://www.openstreetmap.org/#map=16/{lat:.5f}/{lon:.5f}"
            sources.insert(
                0,
                {
                    "title": f"OpenStreetMap พิกัดร้านอาหารรอบ ({lat:.4f}, {lon:.4f})",
                    "uri": osm_url,
                },
            )
    except Exception as exc:
        logger.warning("Overpass POI retrieval failed: %s", exc)

    return poi_lines, sources


THAI_MONTHS = (
    "",
    "มกราคม",
    "กุมภาพันธ์",
    "มีนาคม",
    "เมษายน",
    "พฤษภาคม",
    "มิถุนายน",
    "กรกฎาคม",
    "สิงหาคม",
    "กันยายน",
    "ตุลาคม",
    "พฤศจิกายน",
    "ธันวาคม",
)


def fetch_web_review_snippets(
    location_label: str,
    selected_types: List[str],
    max_per_query: int = 6,
) -> Tuple[List[str], List[Dict[str, str]]]:
    """Fetch web reviews and strictly recent (past 1 month) festival/pop-up news."""
    snippets: List[str] = []
    sources: List[Dict[str, str]] = []
    seen_urls = set()

    if DDGS is None:
        logger.info("ddgs library not installed; skipping web metasearch.")
        return snippets, sources

    short_loc = re.sub(r"พิกัด\s*\([^)]+\)\s*บริเวณ\s*", "", location_label).strip()[:80]
    now = datetime.now()
    thai_month = THAI_MONTHS[now.month]

    # แยกคำค้นเป็น (query_string, timelimit) โดยหมวดเทศกาลบังคับ timelimit="m" (รอบ 1 เดือนล่าสุด)
    query_specs: List[Tuple[str, Optional[str]]] = [
        (f"{short_loc} ร้านลับ ร้านอาหารแนะนำ รีวิว เมนูเด็ด", "y"),
    ]
    if any("Pop-up" in t or "เทศกาล" in t for t in selected_types):
        query_specs.append(
            (f"{short_loc} งานอาหาร บูธอาหาร ตลาดนัด pop up เดือน{thai_month} {now.year}", "m")
        )
    else:
        query_specs.append((f"{short_loc} ร้านอาหารท้องถิ่น ตำรับโบราณ หาทานยาก", "y"))

    try:
        with DDGS(timeout=8) as ddgs:
            for q, t_limit in query_specs:
                results = ddgs.text(q, timelimit=t_limit, max_results=max_per_query) or []
                for item in results:
                    title = (item.get("title") or "").strip()
                    body = (item.get("body") or item.get("snippet") or "").strip()
                    href = (item.get("href") or item.get("url") or "").strip()
                    if title or body:
                        tag_prefix = "[ข่าวอัปเดตรอบ 1 เดือน] " if t_limit == "m" else ""
                        snippets.append(f"- {tag_prefix}[{title}] {body}")
                    if href and href.startswith("http") and href not in seen_urls:
                        seen_urls.add(href)
                        sources.append({"title": title or href, "uri": href})
    except Exception as exc:
        logger.warning("DDGS metasearch warning: %s", exc)

    return snippets, sources


def build_rag_corpus(
    location_text: str,
    selected_types: List[str],
    coords: Optional[Tuple[float, float]] = None,
) -> Tuple[str, List[Dict[str, str]]]:
    """Assemble multi-source Python RAG corpus from OpenStreetMap POIs and Web Search."""
    resolved_coords = coords or forward_geocode_place(location_text)

    osm_lines: List[str] = []
    osm_sources: List[Dict[str, str]] = []
    if resolved_coords is not None:
        osm_lines, osm_sources = fetch_osm_local_pois(resolved_coords[0], resolved_coords[1])

    web_lines, web_sources = fetch_web_review_snippets(location_text, selected_types)

    sections: List[str] = []
    if osm_lines:
        sections.append("=== รายชื่อร้านจริงในพื้นที่จากแผนที่ OpenStreetMap ===\n" + "\n".join(osm_lines))
    if web_lines:
        sections.append("=== บทความรีวิวและข่าวเทศกาลอาหารล่าสุดจากเว็บ ===\n" + "\n".join(web_lines))

    combined_corpus = "\n\n".join(sections).strip()[:6500]

    all_sources: List[Dict[str, str]] = []
    seen = set()
    for src in web_sources + osm_sources:
        if src["uri"] not in seen:
            seen.add(src["uri"])
            all_sources.append(src)

    return combined_corpus, all_sources


# ==========================================
# 5. Main Single-Call Pure-Text NLP Pipeline
# ==========================================
def analyze_special_restaurants(
    client: genai.Client,
    model_name: str,
    location_text: str,
    user_preference: str,
    selected_types: List[str],
    budget_level: str,
    num_results: int = 5,
    coords: Optional[Tuple[float, float]] = None,
) -> AnalysisResult:
    """Retrieve real local data via Python RAG, then invoke Gemini ONCE for structured NLP."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    types_str = ", ".join(selected_types) if selected_types else "ทุกรูปแบบร้านพิเศษ"

    # 1. ดึงข้อมูลจริงด้วย Python (ไม่แตะโควตา Google Search Grounding ของ Gemini)
    retrieved_corpus, sources = build_rag_corpus(
        location_text=location_text,
        selected_types=selected_types,
        coords=coords,
    )

    corpus_for_prompt = (
        retrieved_corpus
        if retrieved_corpus
        else f"ไม่พบข้อมูลแผนที่ภายนอก ให้แนะนำเฉพาะร้านอาหารอิสระที่มีอยู่จริงและเป็นที่รู้จักในย่าน {location_text}"
    )

    prompt = RAG_NLP_PROMPT_TEMPLATE.format(
        today_str=today_str,
        location_text=location_text,
        user_preference=user_preference,
        types_str=types_str,
        budget_level=budget_level,
        retrieved_corpus=corpus_for_prompt,
        num_results=num_results + 2,
    )

    # 2. ยิง Gemini เพียง 1 ครั้งแบบ Pure Text + Structured JSON Schema (ไม่ติด Grounding 429)
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RestaurantNLPReport,
            temperature=0.2,
        ),
    )

    parsed_report = RestaurantNLPReport.model_validate_json(response.text or "{}")
    df, filtered_chain_count, verified_ratio = build_verified_dataframe(
        report=parsed_report,
        grounded_corpus=retrieved_corpus,
        max_rows=num_results,
    )

    return AnalysisResult(
        dataframe=df,
        user_intent_summary=parsed_report.user_intent_summary,
        sources=sources,
        grounded_raw_text=retrieved_corpus,
        filtered_chain_count=filtered_chain_count,
        verified_ratio=verified_ratio,
        api_calls_used=1,
    )


def build_verified_dataframe(
    report: RestaurantNLPReport,
    grounded_corpus: str,
    max_rows: int = 5,
) -> Tuple[pd.DataFrame, int, float]:
    """Apply deterministic chain filtering and RAG faithfulness verification."""
    rows: List[Dict[str, Any]] = []
    filtered_chain_count = 0

    for item in report.restaurants:
        if is_chain_restaurant(item.restaurant_name):
            filtered_chain_count += 1
            logger.info("Chain guardrail filtered out: %s", item.restaurant_name)
            continue

        is_verified, overlap_pct = verify_grounding_faithfulness(
            restaurant_name=item.restaurant_name,
            grounded_corpus=grounded_corpus,
        )
        status_label = "✅ ยืนยันจากคลัง RAG" if is_verified else "⚠️ รอตรวจสอบเพิ่มเติม"

        rows.append(
            {
                "ชื่อร้าน": item.restaurant_name,
                "หมวดความพิเศษ": item.special_category.value,
                "สถานะยืนยันข้อมูล": status_label,
                "คะแนนความตรงใจ (%)": item.preference_match_score,
                "ความมีเอกลักษณ์ (เต็ม 10)": item.uniqueness_score,
                "ความซ้อนทับข้อมูลค้นหา (%)": overlap_pct,
                "ย่าน/จุดตั้งร้าน": item.location_detail,
                "เมนูเด่นที่สกัดได้": item.signature_dishes,
                "Vibe Tags": item.vibe_tags,
                "สรุปรีวิวเชิงบวก (Sentiment+)": item.positive_sentiment,
                "ข้อควรระวัง/คำแนะนำ": item.caveats_and_tips,
                "เหตุผลที่แมตช์กับคุณ": item.match_reasoning,
                "คำแนะนำสำหรับเพื่อนต่างชาติ (EN)": item.english_pitch,
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df, filtered_chain_count, 0.0

    df = (
        df.sort_values(
            by=["คะแนนความตรงใจ (%)", "ความซ้อนทับข้อมูลค้นหา (%)", "ความมีเอกลักษณ์ (เต็ม 10)"],
            ascending=False,
        )
        .head(max_rows)
        .reset_index(drop=True)
    )

    verified_count = (df["สถานะยืนยันข้อมูล"] == "✅ ยืนยันจากคลัง RAG").sum()
    verified_ratio = round((float(verified_count) / len(df)) * 100, 1)
    return df, filtered_chain_count, verified_ratio
