"""Generate Flipkart-themed presentation for Namma Traffic Lens.

Run: python scripts/generate_ppt.py
Output: presentations/Namma_Traffic_Lens_Presentation.pptx
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.util import Inches, Pt, Cm, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# ---------------------------------------------------------------------------
# Flipkart brand colors
# ---------------------------------------------------------------------------
FLIPKART_BLUE = RGBColor(0x04, 0x7B, 0xD5)
FLIPKART_YELLOW = RGBColor(0xF8, 0xE8, 0x31)
FLIPKART_ORANGE = RGBColor(0xF7, 0xA2, 0x00)
DARK_NAVY = RGBColor(0x15, 0x23, 0x36)
LIGHT_BG = RGBColor(0xF1, 0xF3, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK_GRAY = RGBColor(0x4A, 0x4A, 0x4A)

# Paths
OUTPUT_DIR = Path("presentations")
OUTPUT_FILE = OUTPUT_DIR / "Namma_Traffic_Lens_Presentation.pptx"
LOGO_PATH = Path("dev-tools/reference/logo/Flipkart_Symbol_1.png")
# Fallback: check workspace root if running from Gridlock-2/
LOGO_PATH_ALT = Path("../dev-tools/reference/logo/Flipkart_Symbol_1.png")

# Slide dimensions (widescreen 16:9)
SLIDE_WIDTH = Inches(13.333)
SLIDE_HEIGHT = Inches(7.5)


def add_header_bar(slide, title: str) -> None:
    """Add Flipkart blue header bar with title text."""
    # Blue header rectangle
    header = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), SLIDE_WIDTH, Inches(1.1)
    )
    header.fill.solid()
    header.fill.fore_color.rgb = FLIPKART_BLUE
    header.line.fill.background()

    # Title text in header
    tf = header.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.LEFT
    tf.margin_left = Inches(0.5)

    # Yellow accent line below header
    accent = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.1), SLIDE_WIDTH, Inches(0.06)
    )
    accent.fill.solid()
    accent.fill.fore_color.rgb = FLIPKART_YELLOW
    accent.line.fill.background()


def add_logo(slide) -> None:
    """Add Flipkart logo to top-right corner."""
    logo = LOGO_PATH if LOGO_PATH.exists() else LOGO_PATH_ALT
    if logo.exists():
        slide.shapes.add_picture(
            str(logo), Inches(11.8), Inches(0.15), height=Inches(0.8)
        )


def add_body_text(slide, text: str, top: float = 1.5, left: float = 0.5, width: float = 12.0, font_size: int = 16) -> None:
    """Add body text box to slide."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(5.5))
    tf = txBox.text_frame
    tf.word_wrap = True

    for i, line in enumerate(text.strip().split("\n")):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()

        p.text = line
        p.font.size = Pt(font_size)
        p.font.color.rgb = DARK_NAVY
        p.space_after = Pt(8)

        # Bold lines that start with bullet markers
        if line.strip().startswith(("•", "→", "✓")):
            p.font.size = Pt(15)


def add_table(slide, rows: list[list[str]], top: float, left: float, col_widths: list[float]) -> None:
    """Add a formatted table to the slide."""
    from pptx.util import Inches, Pt
    n_rows = len(rows)
    n_cols = len(rows[0])
    total_width = sum(col_widths)

    table_shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top),
        Inches(total_width), Inches(n_rows * 0.5)
    )
    table = table_shape.table

    # Set column widths
    for i, w in enumerate(col_widths):
        table.columns[i].width = Inches(w)

    # Fill data
    for row_idx, row_data in enumerate(rows):
        for col_idx, cell_text in enumerate(row_data):
            cell = table.cell(row_idx, col_idx)
            cell.text = cell_text
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(12)
            p.font.color.rgb = DARK_NAVY

            # Header row styling
            if row_idx == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = FLIPKART_BLUE
                p.font.color.rgb = WHITE
                p.font.bold = True
                p.font.size = Pt(13)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if row_idx % 2 == 1 else LIGHT_BG


def add_placeholder_box(slide, label: str, top: float, left: float, width: float = 5.0, height: float = 3.5) -> None:
    """Add a gray placeholder rectangle for screenshots."""
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = RGBColor(0xE0, 0xE0, 0xE0)
    box.line.color.rgb = RGBColor(0xBB, 0xBB, 0xBB)

    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = f"[ {label} ]"
    p.font.size = Pt(14)
    p.font.color.rgb = DARK_GRAY
    p.alignment = PP_ALIGN.CENTER


def build_presentation() -> None:
    """Generate the full 13-slide presentation."""
    prs = Presentation()
    prs.slide_width = SLIDE_WIDTH
    prs.slide_height = SLIDE_HEIGHT
    blank_layout = prs.slide_layouts[6]  # Blank layout

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 1: Title
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    # Full blue background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_WIDTH, SLIDE_HEIGHT)
    bg.fill.solid()
    bg.fill.fore_color.rgb = FLIPKART_BLUE
    bg.line.fill.background()

    # Project name
    txBox = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(11), Inches(2))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = "Namma Traffic Lens"
    p.font.size = Pt(48)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER

    # Tagline
    p2 = tf.add_paragraph()
    p2.text = "Seeing Bengaluru's parking congestion clearly"
    p2.font.size = Pt(22)
    p2.font.color.rgb = FLIPKART_YELLOW
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(12)

    # Hackathon name
    p3 = tf.add_paragraph()
    p3.text = "Flipkart Gridlock 2.0 — Phase 2 | Theme 1: Parking-Induced Congestion"
    p3.font.size = Pt(14)
    p3.font.color.rgb = WHITE
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(30)

    # Team info
    txBox2 = slide.shapes.add_textbox(Inches(1), Inches(5.5), Inches(11), Inches(1.5))
    tf2 = txBox2.text_frame
    p4 = tf2.paragraphs[0]
    p4.text = "Team OutOfJam"
    p4.font.size = Pt(18)
    p4.font.bold = True
    p4.font.color.rgb = WHITE
    p4.alignment = PP_ALIGN.CENTER

    p5 = tf2.add_paragraph()
    p5.text = "Subhash Medaka (Lead) • Akhil Mende • Pranay Telagathoti"
    p5.font.size = Pt(14)
    p5.font.color.rgb = RGBColor(0xCC, 0xDD, 0xFF)
    p5.alignment = PP_ALIGN.CENTER

    add_logo(slide)

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 2: The Problem
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "The Problem")
    add_logo(slide)
    add_body_text(slide, """
• Illegal parking reduces road capacity by up to 49.9% (IRC research)

• Bengaluru has 298,450 parking violations in just 7 months (Nov 2023 - May 2024)

• Traffic police deploy officers based on INTUITION, not data

• No way to quantify: "How much does parking in Zone X COST the city?"

• No way to know: "Is this zone getting WORSE over time?"

• No way to prove: "Did our enforcement action actually WORK?"

→ Result: Crores lost monthly in preventable congestion
→ Officers patrol the same areas regardless of actual impact
""")

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 3: Our Solution
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Our Solution")
    add_logo(slide)
    add_body_text(slide, """
Namma Traffic Lens: An AI-powered parking congestion intelligence platform

Four pillars:

    DETECT          →    QUANTIFY         →    PREDICT         →    ACT
    Spatial              Economic               Forecasting          Officer
    clustering           impact in ₹            & trend              deployment
    (HDBSCAN +           per zone               detection            recommendations
    Getis-Ord Gi*)       per month              (LightGBM +          + what-if
                                                Mann-Kendall)        simulation


• 138 hotspot clusters discovered across 54 police station zones
• Congestion Impact Score converts violations → ₹ cost
• Causal analysis PROVES enforcement effectiveness (DiD with p-values)
• AI agent answers questions in plain English + animates the map
""")

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 4: System Architecture
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "System Architecture")
    add_logo(slide)
    add_body_text(slide, """
┌─────────────────────────────────────────────────────────────────┐
│  React / Next.js 16 + Deck.gl 9 + MapLibre 5                   │  :3000
│  AI Chat (Vercel AI SDK + DeepSeek/Gemini) • Zustand • TanStack │
└────────────────────────────────┬────────────────────────────────┘
                                 │ REST API (28 endpoints)
┌────────────────────────────────▼────────────────────────────────┐
│  FastAPI + Gunicorn + Uvicorn Workers                           │  :8000
│  JWT Auth • slowapi Rate Limiting • Prometheus /metrics          │
│  Structured JSON Logging • Request-scoped Context               │
└────────────────────────────────┬────────────────────────────────┘
                                 │
┌────────────────────────────────▼────────────────────────────────┐
│  ML Layer: 12 pure-function modules (src/ml/)                    │
│  HDBSCAN • CIS Scorer • Corridors • Causal DiD • Prediction     │
│  Routing • Offenders • Forecasting • Temporal • Spatial Stats    │
└────────────────────────────────┬────────────────────────────────┘
                                 │ DuckDB Spatial
┌────────────────────────────────▼────────────────────────────────┐
│  data/processed/violations.parquet — 289,839 rows × 37 columns   │
└─────────────────────────────────────────────────────────────────┘
""", font_size=11)

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 5: Hotspot Detection
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Hotspot Detection")
    add_logo(slide)
    add_body_text(slide, """
Pipeline:
1. Pre-aggregate 289K violations → 2,516 H3 hexagonal cells (resolution 9)
2. HDBSCAN clustering (min_cluster_size=5, min_samples=3, haversine metric)
   → 138 natural clusters covering 247,966 violations
3. Getis-Ord Gi* statistical validation (z-score, p < 0.05)

Why HDBSCAN over DBSCAN:
• Handles Bengaluru's 5-10× density variation (CBD vs suburbs)
• No need to guess epsilon — adapts to local density
• 82% sensitivity vs 62% for DBSCAN on varying-density data
""", top=1.4)
    add_placeholder_box(slide, "Screenshot: Hotspot Map with clusters", top=4.5, left=4.0, width=5.5, height=2.7)

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 6: Congestion Impact Score
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Congestion Impact Score (CIS)")
    add_logo(slide)
    add_body_text(slide, """
CIS = 0.30×Frequency + 0.10×Severity + 0.25×PeakHour + 0.10×Centrality + 0.25×Congestion

Road capacity grounded in IRC:106-1990 Indian standards:
• Arterial = 1,800 PCU/lane/hr | Collector = 1,000 | Local = 600

Economic model:
• ₹150/vehicle-hour × 45min avg duration × triangular queue propagation

Top 5 zones by impact:
""", font_size=14)

    # Add proper table
    add_table(slide, [
        ["Zone", "Violations", "CIS Score", "Monthly Cost"],
        ["Upparpet", "33,976", "0.69", "₹1.2 Crore"],
        ["Shivajinagar", "28,445", "0.63", "₹95 Lakhs"],
        ["Malleshwaram", "22,100", "0.55", "₹78 Lakhs"],
        ["Koramangala", "18,920", "0.51", "₹62 Lakhs"],
        ["Jayanagar", "15,670", "0.48", "₹54 Lakhs"],
    ], top=4.5, left=2.0, col_widths=[2.5, 2.0, 2.0, 2.5])

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 7: Causal Analysis & Corridors
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Causal Analysis & Congestion Corridors")
    add_logo(slide)
    add_body_text(slide, """
Enforcement Effectiveness (Difference-in-Differences):
• Detect weeks with >30% violation drop → candidate enforcement events
• Find control zone with similar pre-intervention trend (Pearson r > 0.8)
• Estimate causal effect with OLS regression + p-value
• Result: "Deployment to Halasur in Week 15 caused 56% reduction (p=0.04)"

Congestion Corridors (Graph Analysis):
• Build proximity graph from zone centroids (NetworkX)
• Edge = two zones within 2km both above congestion threshold
• Extract linear chains (min 3 nodes) = corridor requiring coordinated enforcement
• Example: Upparpet → Shivajinagar → Malleshwaram (3-zone corridor)

Repeat Offenders:
• 3,000 vehicles with 5+ violations identified (8.1% of all violations)
• Classified: fixed-location, commuter, city-wide patterns
• Single tow of fixed-location offender = permanent removal of violation source
""", font_size=13)

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 8: Temporal & Prediction
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Temporal Intelligence & Prediction")
    add_logo(slide)
    add_body_text(slide, """
Temporal Patterns:
• Peak violation hours: 10:00-11:00 AM weekdays
• PELT change-point detection identifies enforcement regime shifts
• Mann-Kendall nonparametric trend test → emerging hotspot classification

Violation Prediction (LightGBM):
• Optuna-tuned hyperparameters (30-trial study)
• Features: temporal lags (yesterday same zone+hour), 7-day rolling stats
• Multi-seed averaging (4 seeds) for stable predictions
• R² = 0.54 — enables PREEMPTIVE deployment

15-Minute Alert System:
• Zone-specific thresholds (75th percentile — self-calibrating)
• Matches ASTraM's actual 15-minute operational cadence
• 54 zones monitored, alerts ranked by priority (HIGH/MEDIUM/LOW)
""", font_size=14)
    add_placeholder_box(slide, "Screenshot: Heatmap + Trend Chart", top=5.2, left=4.0, width=5.5, height=2.0)

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 9: AI Agent & Simulation
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "AI Agent & What-If Simulation")
    add_logo(slide)
    add_body_text(slide, """
AI Agent (DeepSeek + Gemini failover):
• Natural language queries → map animations + data insights
• 6 tool calls: filterMap, flyToZone, simulateEnforcement,
  getCongestion, getDeployment, getZoneDetails
• "Show worst zones on Tuesdays" → clusters highlight, camera flies

Example interactions:
  User: "What's happening in Koramangala?"
  → AI flies map to zone, shows stats, suggests deployment

What-If Simulation:
• Select zone + adjust officer count (1-10 slider)
• ~9% reduction per officer (empirical, capped 55%)
• "Explain This Result" button → streaming economic breakdown:
  - Violations prevented, ₹ saved, peak-hour recommendation
• Enables budget justification: "₹X investment → ₹Y congestion savings"
""", font_size=14)
    add_placeholder_box(slide, "Screenshot: AI Chat + What-If Slider", top=5.0, left=4.0, width=5.5, height=2.2)

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 10: Dashboard Demo
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Dashboard Demo")
    add_logo(slide)
    add_placeholder_box(slide, "Screenshot: Map View (full-bleed with KPI bar)", top=1.4, left=0.3, width=6.2, height=3.0)
    add_placeholder_box(slide, "Screenshot: Analytics Tab", top=1.4, left=6.8, width=6.2, height=3.0)
    add_placeholder_box(slide, "Screenshot: Deploy Tab", top=4.6, left=0.3, width=6.2, height=2.7)
    add_placeholder_box(slide, "Screenshot: AI Chat in action", top=4.6, left=6.8, width=6.2, height=2.7)

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 11: Scalability & Impact
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Scalability & Real-World Impact")
    add_logo(slide)
    add_body_text(slide, """
Current Performance:
• 289,839 records loaded in 4 seconds
• 28 API endpoints, 81 tests passing
• Single Docker container deployment

Scale Path (ASTraM Integration):
• 9,000+ AI cameras × 30s interval = 93 req/s
• Single Gunicorn container handles 140 req/s ✓
• Horizontal: K8s HPA → 200K req/min
• Storage: DuckDB → MotherDuck for TB-scale

Real-World Impact:
• "Upparpet loses ₹1.2 Crore/month from illegal parking"
• Enforcement becomes DATA-DRIVEN, not intuition-based
• Officers deploy WHERE and WHEN the data says — maximum impact per shift
• ASTraM-compatible: 15-minute alert cadence, zone-level reporting
• Multi-city ready: Vijayawada already adopted ASTraM (2025)
""")

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 12: Future Scope
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    add_header_bar(slide, "Future Scope")
    add_logo(slide)
    add_body_text(slide, """
Near-term (Next 3 months):
• AI Agent Helper — full natural language control of the dashboard
  (6 tool calls: filter, fly, simulate, query congestion/deployment/zone)
• Mobile app for field officers — push notifications with zone assignments
• Real-time CCTV feed integration via Kafka streaming pipeline

Medium-term (6-12 months):
• Multi-city expansion — Vijayawada (already adopted ASTraM), Hyderabad, Pune
• Computer vision overlay — detect occupied/empty parking from camera feeds
• Dynamic pricing model — congestion-based parking fee recommendations

Long-term:
• MotherDuck (cloud DuckDB) for TB-scale historical analytics
• GNN on road network for congestion propagation modeling
• Digital twin — simulate entire city traffic with enforcement scenarios
• Integration with BATCS (adaptive traffic signal system at 165 junctions)
""")

    # ══════════════════════════════════════════════════════════════════════════
    # SLIDE 13: Thank You
    # ══════════════════════════════════════════════════════════════════════════
    slide = prs.slides.add_slide(blank_layout)
    # Blue background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, SLIDE_WIDTH, SLIDE_HEIGHT)
    bg.fill.solid()
    bg.fill.fore_color.rgb = FLIPKART_BLUE
    bg.line.fill.background()

    txBox = slide.shapes.add_textbox(Inches(1), Inches(2), Inches(11), Inches(4))
    tf = txBox.text_frame
    p = tf.paragraphs[0]
    p.text = "Thank You"
    p.font.size = Pt(44)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER

    p2 = tf.add_paragraph()
    p2.text = "Namma Traffic Lens — Team OutOfJam"
    p2.font.size = Pt(20)
    p2.font.color.rgb = FLIPKART_YELLOW
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(30)

    p3 = tf.add_paragraph()
    p3.text = "Subhash Medaka (Lead) • Akhil Mende • Pranay Telagathoti"
    p3.font.size = Pt(16)
    p3.font.color.rgb = WHITE
    p3.alignment = PP_ALIGN.CENTER
    p3.space_before = Pt(16)

    p4 = tf.add_paragraph()
    p4.text = "github.com/subhash1208/Gridlock-2"
    p4.font.size = Pt(14)
    p4.font.color.rgb = RGBColor(0xCC, 0xDD, 0xFF)
    p4.alignment = PP_ALIGN.CENTER
    p4.space_before = Pt(20)

    p5 = tf.add_paragraph()
    p5.text = "Questions?"
    p5.font.size = Pt(28)
    p5.font.color.rgb = WHITE
    p5.alignment = PP_ALIGN.CENTER
    p5.space_before = Pt(40)

    add_logo(slide)

    # ══════════════════════════════════════════════════════════════════════════
    # Save
    # ══════════════════════════════════════════════════════════════════════════
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_FILE))
    print(f"Presentation saved to: {OUTPUT_FILE}")
    print(f"Slides: {len(prs.slides)}")


if __name__ == "__main__":
    build_presentation()
