import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import os
from datetime import datetime

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH = r"E:\NIET\Final Year Project\model\skin_disease_model.h5"
DATASET_DIR = "dataset/train"
IMG_SIZE = 224

DISEASE_INFO = {
    "Acne": {
        "desc": "A common skin condition where hair follicles become clogged with oil and dead skin cells, causing pimples, blackheads, and whiteheads.",
        "severity": "mild",
        "tips": "Keep skin clean, avoid touching your face, use non-comedogenic products, and consider benzoyl peroxide or salicylic acid treatments.",
    },
    "Actinic_Keratosis": {
        "desc": "A rough, scaly patch on the skin caused by years of sun exposure. Considered a precancerous condition that may develop into skin cancer.",
        "severity": "serious",
        "tips": "Avoid sun exposure, use SPF 50+ sunscreen daily, and see a dermatologist promptly for evaluation and treatment.",
    },
    "Benign_tumors": {
        "desc": "Non-cancerous growths on the skin such as lipomas, fibromas, or dermatofibromas. Generally harmless but should be monitored.",
        "severity": "mild",
        "tips": "Monitor for changes in size, shape, or color. Consult a dermatologist if any changes are noticed.",
    },
    "Bullous": {
        "desc": "A blistering skin disorder characterized by large, fluid-filled blisters. Can be autoimmune in origin (e.g., Bullous Pemphigoid).",
        "severity": "serious",
        "tips": "Seek immediate medical attention. Avoid bursting blisters. Treatment usually involves corticosteroids under medical supervision.",
    },
    "Candidiasis": {
        "desc": "A fungal infection caused by Candida yeast, presenting as red, itchy rashes often in skin folds, mouth, or genitals.",
        "severity": "moderate",
        "tips": "Keep affected areas dry and clean, use antifungal creams, wear breathable clothing, and consult a doctor if persistent.",
    },
    "DrugEruption": {
        "desc": "An adverse skin reaction to a medication, ranging from mild rashes to severe conditions like Stevens-Johnson syndrome.",
        "severity": "serious",
        "tips": "Stop the suspected medication immediately and seek urgent medical evaluation. Do not restart without a doctor's guidance.",
    },
    "Eczema": {
        "desc": "A chronic inflammatory skin condition causing red, itchy, and inflamed patches. Often linked to allergies and asthma.",
        "severity": "moderate",
        "tips": "Moisturize frequently, avoid known irritants and allergens, use prescribed topical steroids, and keep nails short to prevent scratching.",
    },
    "Infestations_Bites": {
        "desc": "Skin reactions caused by insect bites or infestations such as scabies or lice, leading to itching, redness, and bumps.",
        "severity": "mild",
        "tips": "Use insect repellents, treat with prescribed antiparasitic medications, wash clothing and bedding at high temperatures.",
    },
    "Lichen": {
        "desc": "Lichen Planus is an inflammatory condition causing purplish, flat-topped bumps on the skin or white patches in the mouth.",
        "severity": "moderate",
        "tips": "Avoid stress and irritants, use topical corticosteroids as prescribed, and consult a dermatologist for persistent cases.",
    },
    "Lupus": {
        "desc": "A systemic autoimmune disease where the immune system attacks healthy tissue. The butterfly-shaped facial rash is a hallmark sign.",
        "severity": "serious",
        "tips": "Avoid sun exposure, use SPF 50+ sunscreen, follow prescribed immunosuppressive treatment, and have regular medical check-ups.",
    },
    "Moles": {
        "desc": "Common pigmented skin growths made up of melanocytes. Most moles are benign but some can develop into melanoma.",
        "severity": "mild",
        "tips": "Follow the ABCDE rule (Asymmetry, Border, Color, Diameter, Evolving). See a dermatologist annually for skin checks.",
    },
    "Psoriasis": {
        "desc": "A chronic autoimmune condition causing rapid skin cell buildup, resulting in scaling, silver-white patches, and red inflamed skin.",
        "severity": "moderate",
        "tips": "Moisturize regularly, avoid triggers like stress and smoking, use prescribed topical treatments or biologics as directed.",
    },
    "Rosacea": {
        "desc": "A chronic skin condition causing persistent redness, visible blood vessels, and sometimes acne-like bumps mainly on the face.",
        "severity": "mild",
        "tips": "Avoid sun exposure, spicy food, and alcohol. Use gentle skincare, SPF daily, and consult a dermatologist for treatment.",
    },
    "Seborrh_Keratoses": {
        "desc": "Common non-cancerous skin growths that appear as brown, black, or light tan waxy or scaly patches. Very common in older adults.",
        "severity": "mild",
        "tips": "No treatment is necessary unless irritated. A dermatologist can remove them via cryotherapy or electrosurgery if desired.",
    },
    "SkinCancer": {
        "desc": "Abnormal growth of skin cells most often caused by UV radiation. Includes basal cell carcinoma, squamous cell carcinoma, and melanoma.",
        "severity": "serious",
        "tips": "See a dermatologist immediately. Early detection is critical. Avoid tanning beds and use broad-spectrum SPF 50+ sunscreen.",
    },
    "Sun_Sunlight_Damage": {
        "desc": "Skin damage caused by prolonged UV exposure including sunburn, premature aging, hyperpigmentation, and increased cancer risk.",
        "severity": "moderate",
        "tips": "Apply SPF 50+ sunscreen daily, wear protective clothing, avoid peak sun hours (10am–4pm), and stay hydrated.",
    },
    "Tinea": {
        "desc": "A fungal skin infection (ringworm, athlete's foot, jock itch) causing ring-shaped scaly rashes. Contagious but treatable.",
        "severity": "mild",
        "tips": "Keep skin dry and clean, use antifungal cream or powder, avoid sharing towels/shoes, and complete the full treatment course.",
    },
    "Unknown_Normal": {
        "desc": "The image does not show a recognizable skin disease. The skin appears normal or the condition could not be classified with certainty.",
        "severity": "mild",
        "tips": "If you have concerns about your skin, consult a dermatologist for a professional in-person evaluation.",
    },
    "Vascular_Tumors": {
        "desc": "Tumors arising from blood or lymphatic vessels, including hemangiomas and angiosarcomas. Range from benign to malignant.",
        "severity": "serious",
        "tips": "Consult a dermatologist or vascular specialist promptly. Biopsy may be needed to rule out malignancy.",
    },
    "Vasculitis": {
        "desc": "Inflammation of the blood vessels causing rashes, purplish spots, and ulcers. Can affect multiple organs and is often autoimmune.",
        "severity": "serious",
        "tips": "Seek urgent medical attention. Treatment involves immunosuppressive therapy under specialist care.",
    },
    "Vitiligo": {
        "desc": "A long-term condition where patches of skin lose their pigment due to destruction of melanocytes, causing white discolored patches.",
        "severity": "mild",
        "tips": "Use sunscreen on depigmented areas, consider phototherapy (NB-UVB), camouflage cosmetics, and consult a dermatologist.",
    },
    "Warts": {
        "desc": "Small, rough skin growths caused by the human papillomavirus (HPV). Common, contagious, and usually harmless.",
        "severity": "mild",
        "tips": "Avoid touching or picking warts. Treatments include salicylic acid, cryotherapy, or laser removal by a dermatologist.",
    },
}

SEVERITY_COLOR = {
    "mild":     ("#16a34a", "#f5b67a", "🟢"),
    "moderate": ("#d97706", "#fef3c7", "🟡"),
    "serious":  ("#dc2626", "#fee2e2", "🔴"),
}

# ─────────────────────────────────────────────
# PAGE SETUP
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SkinSense AI — Skin Disease Detection",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display:ital@0;1&display=swap');

/* ── Root variables ── */
:root {
    --blue-600: #2563eb;
    --blue-500: #3b82f6;
    --blue-50:  #eff6ff;
    --green-600:#16a34a;
    --green-50: #f0fdf4;
    --slate-900:#0f172a;
    --slate-700:#334155;
    --slate-500:#64748b;
    --slate-200:#e2e8f0;
    --slate-50:  #f8fafc;
    --white:    #ffffff;
    --radius:   14px;
    --shadow:   0 4px 24px rgba(15,23,42,0.08);
    --shadow-md:0 8px 40px rgba(15,23,42,0.12);
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif !important;
    color: var(--slate-700);
    background-color: #f0f4f8;
}
.main .block-container { padding: 2rem 2.5rem 4rem; max-width: 1100px; }

/* ── Header bar ── */
.header-bar {
    display: flex;
    align-items: center;
    gap: 14px;
    background: linear-gradient(135deg, #1e40af 0%, #0ea5e9 100%);
    border-radius: var(--radius);
    padding: 1.4rem 2rem;
    margin-bottom: 2rem;
    box-shadow: var(--shadow-md);
}
.header-icon { font-size: 2.4rem; }
.header-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.8rem;
    color: var(--white);
    margin: 0;
    line-height: 1.2;
}
.header-sub {
    font-size: 0.85rem;
    color: rgba(255,255,255,0.8);
    margin: 0;
    font-weight: 400;
}
.nav-pills {
    margin-left: auto;
    display: flex;
    gap: 8px;
}
.nav-pill {
    background: rgba(255,255,255,0.18);
    color: white;
    border-radius: 999px;
    padding: 6px 16px;
    font-size: 0.82rem;
    font-weight: 500;
    border: 1px solid rgba(255,255,255,0.3);
    text-decoration: none;
}

/* ── Cards ── */
.card {
    background: var(--white);
    border-radius: var(--radius);
    padding: 1.8rem;
    box-shadow: var(--shadow);
    margin-bottom: 1.4rem;
    border: 1px solid var(--slate-200);
}
.card-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.2rem;
    color: var(--slate-900);
    margin-bottom: 0.5rem;
}
.card-sub {
    font-size: 0.87rem;
    color: var(--slate-500);
    margin-bottom: 1.2rem;
}

/* ── Upload zone ── */
.upload-hint {
    text-align: center;
    color: var(--slate-500);
    font-size: 0.88rem;
    padding: 0.8rem;
    background: var(--blue-50);
    border-radius: 10px;
    border: 1.5px dashed var(--blue-500);
    margin-bottom: 1rem;
}

/* ── Result card ── */
.result-card {
    border-radius: var(--radius);
    padding: 1.6rem 2rem;
    box-shadow: var(--shadow-md);
    margin-bottom: 1rem;
}
.result-disease {
    font-family: 'DM Serif Display', serif;
    font-size: 1.7rem;
    font-weight: 700;
    margin: 0.3rem 0;
}
.result-confidence {
    font-size: 0.95rem;
    font-weight: 500;
    margin-bottom: 0.8rem;
}
.result-desc {
    font-size: 0.92rem;
    line-height: 1.6;
    margin-bottom: 1rem;
    color: black;
}
.result-tip {
    font-size: 0.88rem;
    font-style: italic;
    opacity: 0.85;
    color: black;
}
.conf-bar-bg {
    background: rgba(0,0,0,0.1);
    border-radius: 999px;
    height: 8px;
    margin: 6px 0 12px;
    overflow: hidden;
}
.conf-bar-fill {
    height: 8px;
    border-radius: 999px;
    background: currentColor;
    transition: width 0.6s ease;
}

/* ── History item ── */
.hist-item {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 10px 14px;
    border-radius: 10px;
    background: var(--slate-50);
    border: 1px solid var(--slate-200);
    margin-bottom: 8px;
    font-size: 0.88rem;
}
.hist-badge {
    font-size: 0.75rem;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    margin-left: auto;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: var(--white) !important;
    border-right: 1px solid var(--slate-200);
}
.sidebar-section {
    background: var(--slate-50);
    border-radius: 10px;
    padding: 1rem 1.1rem;
    margin-bottom: 1rem;
    border: 1px solid var(--slate-200);
}
.sidebar-section h4 {
    color: var(--blue-600);
    font-size: 0.9rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
.tag {
    display: inline-block;
    background: var(--blue-50);
    color: var(--blue-600);
    border-radius: 999px;
    padding: 3px 11px;
    font-size: 0.78rem;
    font-weight: 500;
    margin: 3px 2px;
    border: 1px solid #bfdbfe;
}

/* ── Streamlit overrides ── */
div[data-testid="stFileUploader"] {
    background: var(--white);
    border-radius: var(--radius);
    padding: 0.5rem;
}
div.stButton > button {
    background: linear-gradient(135deg, #1e40af, #0ea5e9);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.65rem 2rem;
    font-size: 1rem;
    font-weight: 600;
    font-family: 'DM Sans', sans-serif;
    width: 100%;
    box-shadow: 0 4px 12px rgba(37,99,235,0.35);
    transition: all 0.2s ease;
    cursor: pointer;
}
div.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(37,99,235,0.4);
}
div[data-testid="stAlert"] { border-radius: 10px; }
footer { visibility: hidden; }
#MainMenu { visibility: hidden; }
.stDeployButton { display:none; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MODEL & STATE
# ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data(show_spinner=False)
def get_class_names():
    if os.path.exists(DATASET_DIR):
        return sorted(os.listdir(DATASET_DIR))
    return list(DISEASE_INFO.keys())

def preprocess(img):
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_float = img_resized.astype("float32") / 255.0
    return np.expand_dims(img_float, axis=0), img_rgb

def get_disease_info(name):
    for key in DISEASE_INFO:
        if key.lower() in name.lower() or name.lower() in key.lower():
            return DISEASE_INFO[key]
    return {
        "desc": "A skin condition identified by the AI model. Please consult a qualified dermatologist for a professional diagnosis.",
        "severity": "moderate",
        "tips": "Consult a dermatologist for accurate diagnosis and treatment.",
    }

if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 0.5rem;">
        <div style="font-size:3rem;">🩺</div>
        <div style="font-family:'DM Serif Display',serif; font-size:1.2rem; color:#1e40af; font-weight:700;">SkinSense AI</div>
        <div style="font-size:0.78rem; color:#64748b;">Powered by Deep Learning</div>
    </div>
    <hr style="border-color:#e2e8f0; margin: 0.8rem 0;">
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <h4>🧠 About This System</h4>
        <p style="font-size:0.84rem; color:#475569; line-height:1.6; margin:0;">
        This AI system uses a <b>CNN model (MobileNetV2)</b> trained on dermatological datasets to classify
        skin conditions from uploaded images. It provides confidence scores and informational guidance — not medical diagnosis.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <h4>📋 How to Use</h4>
        <ol style="font-size:0.83rem; color:#475569; margin:0; padding-left:1.1rem; line-height:1.8;">
            <li>Upload a clear, well-lit skin image</li>
            <li>Ensure the affected area is in focus</li>
            <li>Click <b>Analyze Skin</b></li>
            <li>Review the AI prediction</li>
            <li>Consult a doctor for confirmation</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='sidebar-section'><h4>🦠 Supported Conditions (23)</h4>", unsafe_allow_html=True)
    diseases_display = [
        "Acne","Actinic Keratosis","Benign Tumors","Bullous","Candidiasis",
        "Drug Eruption","Eczema","Infestations & Bites","Lichen","Lupus",
        "Moles","Psoriasis","Rosacea","Seborrheic Keratoses","Skin Cancer",
        "Sun Damage","Tinea","Unknown/Normal","Vascular Tumors",
        "Vasculitis","Vitiligo","Warts",
    ]
    for d in diseases_display:
        st.markdown(f"<span class='tag'>{d}</span>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("""
    <div class="sidebar-section">
        <h4>⚠️ Disclaimer</h4>
        <p style="font-size:0.8rem; color:#92400e; line-height:1.5; margin:0; background:#fef3c7; padding:8px; border-radius:8px;">
        This tool is for <b>educational purposes only</b> and is not a substitute for professional medical advice, diagnosis, or treatment.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="header-bar">
    <div class="header-icon">🩺</div>
    <div>
        <p class="header-title">AI-Based Skin Disease Detection</p>
        <p class="header-sub">Deep Learning · MobileNetV2 · Image Classification</p>
    </div>
    <div class="nav-pills">
        <span class="nav-pill">🏠 Home</span>
        <span class="nav-pill">📤 Upload</span>
        <span class="nav-pill">📊 Results</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
model_loaded = False
class_names = []
with st.spinner("⚙️ Loading AI model, please wait..."):
    try:
        model = load_model()
        class_names = get_class_names()
        model_loaded = True
    except Exception as e:
        st.error(f"❌ Could not load model: `{e}`\n\nPlease check the model path in `app.py`.")

# ─────────────────────────────────────────────
# MAIN LAYOUT
# ─────────────────────────────────────────────
col_upload, col_result = st.columns([1, 1], gap="large")

# ── LEFT: Upload ──────────────────────────────
with col_upload:
    st.markdown("""
    <div class="card">
        <div class="card-title">📤 Upload Skin Image</div>
        <div class="card-sub">Drag & drop or browse to select a clear photo of the affected skin area.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="upload-hint">
        📁 Supported formats: <b>JPG · JPEG · PNG</b> &nbsp;|&nbsp; Max size: 200 MB
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        label="Choose an image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed"
    )

    analyze_clicked = False
    if uploaded_file:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        st.image(img_rgb, caption="📷 Uploaded Image Preview", use_container_width=True)
        st.markdown("<br>", unsafe_allow_html=True)
        analyze_clicked = st.button("🔬 Analyze Skin", use_container_width=True)

# ── RIGHT: Results ────────────────────────────
with col_result:
    st.markdown("""
    <div class="card">
        <div class="card-title">📊 Analysis Results</div>
        <div class="card-sub">AI prediction will appear here after you click Analyze.</div>
    </div>
    """, unsafe_allow_html=True)

    if not uploaded_file:
        st.markdown("""
        <div style="text-align:center; padding: 3rem 1rem; color:#94a3b8;">
            <div style="font-size:4rem; margin-bottom:1rem;">🔍</div>
            <div style="font-size:1rem; font-weight:500;">No image uploaded yet</div>
            <div style="font-size:0.85rem; margin-top:0.4rem;">Upload an image on the left to get started</div>
        </div>
        """, unsafe_allow_html=True)

    elif analyze_clicked and model_loaded:
        with st.spinner("🧠 Analyzing... Please wait"):
            import time; time.sleep(0.6)   # brief pause for UX
            input_tensor, _ = preprocess(img_bgr)
            preds = model.predict(input_tensor, verbose=0)

        idx        = int(np.argmax(preds))
        confidence = float(np.max(preds))
        disease    = class_names[idx] if class_names else "Unknown"
        info       = get_disease_info(disease)
        sev        = info["severity"]
        color, bg, emoji = SEVERITY_COLOR.get(sev, ("#64748b", "#f8fafc", "⚪"))
        conf_pct   = f"{confidence * 100:.1f}"

        # ── Result card ──
        st.markdown(f"""
        <div class="result-card" style="background:{bg}; border: 2px solid {color}30;">
            <div style="display:flex; align-items:center; gap:8px; margin-bottom:4px;">
                <span style="font-size:1.1rem;">{emoji}</span>
                <span style="font-size:0.78rem; font-weight:700; color:{color}; text-transform:uppercase; letter-spacing:0.08em;">
                    {sev.upper()} CONDITION
                </span>
            </div>
            <div class="result-disease" style="color:{color};">{disease}</div>
            <div class="result-confidence" style="color:{color};">
                Confidence: {conf_pct}%
            </div>
            <div class="conf-bar-bg" style="color:{color};">
                <div class="conf-bar-fill" style="width:{conf_pct}%; background:{color};"></div>
            </div>
            <div class="result-desc">{info['desc']}</div>
            <div style="height:1px; background:{color}20; margin-bottom:0.8rem;"></div>
            <div class="result-tip">💡 <b>Tip:</b> {info['tips']}</div>
        </div>
        """, unsafe_allow_html=True)

        # All class probabilities
        if len(class_names) > 1:
            with st.expander("📈 View all class probabilities"):
                sorted_idx = np.argsort(preds[0])[::-1]
                for i in sorted_idx[:6]:
                    name = class_names[i] if i < len(class_names) else f"Class {i}"
                    prob = float(preds[0][i]) * 100
                    bar  = "█" * int(prob / 5)
                    st.markdown(
                        f"`{name:<20}` **{prob:5.1f}%** `{bar}`"
                    )

        # Save to history
        st.session_state.history.append({
            "disease": disease,
            "confidence": conf_pct,
            "severity": sev,
            "color": color,
            "emoji": emoji,
            "time": datetime.now().strftime("%H:%M:%S"),
        })

        st.success("✅ Analysis complete! Remember to consult a dermatologist for professional advice.")

    elif analyze_clicked and not model_loaded:
        st.error("⚠️ Model is not loaded. Please check the model path.")

    elif uploaded_file and not analyze_clicked:
        st.markdown("""
        <div style="text-align:center; padding:2rem; color:#64748b;">
            <div style="font-size:3rem;">👆</div>
            <div style="font-size:0.95rem; margin-top:0.5rem;">Click <b>Analyze Skin</b> to get results</div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HISTORY
# ─────────────────────────────────────────────
if st.session_state.history:
    st.markdown("---")
    st.markdown("""
    <div class="card-title" style="margin-bottom:0.8rem;">🕑 Prediction History</div>
    """, unsafe_allow_html=True)

    history_reversed = list(reversed(st.session_state.history))
    cols = st.columns(min(len(history_reversed), 3))
    for i, entry in enumerate(history_reversed[:6]):
        with cols[i % 3]:
            st.markdown(f"""
            <div class="hist-item">
                <span>{entry['emoji']}</span>
                <div>
                    <div style="font-weight:600; font-size:0.9rem;">{entry['disease']}</div>
                    <div style="color:#94a3b8; font-size:0.78rem;">{entry['time']}</div>
                </div>
                <span class="hist-badge" style="background:{entry['color']}20; color:{entry['color']};">
                    {entry['confidence']}%
                </span>
            </div>
            """, unsafe_allow_html=True)

    if st.button("🗑️ Clear History", key="clear_hist"):
        st.session_state.history = []
        st.rerun()

# ─────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; padding: 2rem 0 1rem; color:#94a3b8; font-size:0.8rem; border-top: 1px solid #e2e8f0; margin-top: 2rem;">
    <b style="color:#1e40af;">SkinSense AI</b> · Final Year Project · Built with Streamlit & TensorFlow &nbsp;|&nbsp;
    <span>⚕️ Not a substitute for professional medical advice</span>
</div>
""", unsafe_allow_html=True)