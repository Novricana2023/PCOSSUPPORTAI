"""
Umoyo AI — Intelligent PCOS Health Companion
streamlit run app.py
"""

import os, json, warnings
import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Umoyo AI · PCOS Health Companion",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;600;700&family=Lato:wght@300;400;600;700&display=swap');
html,body,[class*="css"]{font-family:'Lato',sans-serif;}
.stApp{background:#FBF7F9;}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#FDE8EE 0%,#EEE6F8 100%);border-right:1px solid #EDD5E3;}
h1,h2,h3{font-family:'Cormorant Garamond',serif!important;color:#9B3D5C!important;}
.stButton>button{background:linear-gradient(135deg,#E8849A,#C96080)!important;color:#fff!important;border:none!important;border-radius:22px!important;font-family:'Lato',sans-serif!important;font-weight:600!important;letter-spacing:.04em!important;padding:.45rem 1.4rem!important;}
.stButton>button:hover{opacity:.88!important;}
.stChatMessage{background:#fff!important;border:1px solid #F5EAF1!important;border-radius:14px!important;margin-bottom:8px!important;}
.metric-card{background:#fff;border:1px solid #F5EAF1;border-radius:16px;padding:1.2rem;margin-bottom:12px;}
.metric-label{font-size:.72rem;color:#9E7A8E;font-weight:700;letter-spacing:.08em;text-transform:uppercase;margin-bottom:4px;}
.metric-value{font-family:'Cormorant Garamond',serif;font-size:2rem;font-weight:700;color:#9B3D5C;line-height:1;}
.metric-sub{font-size:.72rem;color:#9E7A8E;margin-top:2px;}
.welcome-banner{background:linear-gradient(135deg,#FDE8EE 0%,#EEE6F8 100%);border:1px solid #EDD5E3;border-radius:20px;padding:2rem;margin-bottom:1.5rem;}
.welcome-tag{font-size:.72rem;color:#9E7A8E;letter-spacing:.14em;text-transform:uppercase;margin-bottom:6px;}
.welcome-title{font-family:'Cormorant Garamond',serif;font-size:2rem;font-weight:700;color:#9B3D5C;line-height:1.25;margin-bottom:6px;}
.welcome-sub{font-size:.85rem;color:#6B4A5E;font-weight:300;}
.disclaimer{background:#EEE6F8;border-radius:10px;padding:.75rem 1rem;font-size:.75rem;color:#6B4A5E;text-align:center;margin-top:2rem;}
.tag-rose{display:inline-block;background:#FDE8EE;color:#C96080;font-size:.65rem;font-weight:700;letter-spacing:.08em;text-transform:uppercase;padding:3px 10px;border-radius:10px;}
.insight-card{background:#fff;border:1px solid #F5EAF1;border-radius:12px;padding:.9rem;margin-bottom:10px;}
.risk-low{background:#EAFAF0;border-left:4px solid #6BAF8A;border-radius:10px;padding:1rem;}
.risk-mod{background:#FFF8EC;border-left:4px solid #C5A070;border-radius:10px;padding:1rem;}
.risk-high{background:#FDE8EE;border-left:4px solid #C96080;border-radius:10px;padding:1rem;}
</style>
""", unsafe_allow_html=True)

# ── Constants ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are Umoyo, a warm, professional, and knowledgeable AI health companion "
    "specialising in PCOS (Polycystic Ovary Syndrome). Provide accurate, evidence-based "
    "information about symptoms, management, nutrition, fitness, and mental wellness. "
    "Be empathetic, supportive, and encouraging. "
    "CRITICAL: You are NOT a doctor. Never diagnose. Always encourage users to consult "
    "qualified healthcare professionals. Keep responses conversational and clear."
)

DISCLAIMER = (
    "⚕ Umoyo is an AI health companion for education and wellness support only. "
    "It is not a substitute for professional medical advice, diagnosis, or treatment. "
    "Always consult a qualified healthcare provider for medical concerns."
)

SUGGESTED_QUESTIONS = [
    "What are the most common PCOS symptoms?",
    "How does diet affect PCOS hormones?",
    "What exercises help with PCOS?",
    "Can PCOS affect fertility?",
    "How do I manage irregular periods naturally?",
    "What is insulin resistance and how does it relate to PCOS?",
]

# ── Load ML model ──────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_artifacts")
    model   = joblib.load(os.path.join(base, "best_svc_model.joblib"))
    scaler  = joblib.load(os.path.join(base, "scaler.joblib"))
    with open(os.path.join(base, "feature_names.json")) as f:
        features = json.load(f)
    return model, scaler, features

model, scaler, feature_names = load_model()

# ── Anthropic streaming ────────────────────────────────────────────────────
def stream_claude(messages: list, placeholder):
    api_key = os.getenv("ANTHROPIC_API_KEY", "")
    if not api_key:
        placeholder.markdown(
            "⚠️ ANTHROPIC_API_KEY not configured. Add it to your `.env` file and restart."
        )
        return "API key not configured."
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
        full = ""
        with client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                full += text
                placeholder.markdown(full + "▌")
        placeholder.markdown(full)
        return full
    except Exception as e:
        msg = f"Connection issue: {e}. Please try again."
        placeholder.markdown(msg)
        return msg

# ── Session state ──────────────────────────────────────────────────────────
def init_state():
    defaults = {
        "messages": [{
            "role": "assistant",
            "content": (
                "Hello.\n\n"
                "I'm Umoyo — your intelligent PCOS health companion.\n\n"
                "I can help you understand PCOS symptoms, nutrition, fitness, "
                "cycle patterns, mental wellness, and more.\n\n"
                "How can I support you today?"
            ),
        }],
        "symptom_log": {},
        "cycle_data": {"last_period": "", "cycle_length": 28, "period_length": 5},
        "mood_log": [],
        "wellness_score": 72,
        "risk_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1rem 0 .5rem;'>
        <div style='width:56px;height:56px;border-radius:50%;
            background:linear-gradient(135deg,#E8849A,#C96080);
            display:inline-flex;align-items:center;justify-content:center;
            font-size:26px;margin-bottom:8px;'>🌸</div>
        <div style='font-family:Cormorant Garamond,serif;font-size:1.5rem;
            font-weight:700;color:#9B3D5C;'>UMOYO AI</div>
        <div style='font-size:.68rem;color:#9E7A8E;letter-spacing:.1em;
            text-transform:uppercase;'>PCOS Health Companion</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")
    page = st.radio("Navigate", [
        "🏠 Home", "💬 AI Companion", "📊 Risk Assessment",
        "📅 Symptom Tracker", "🌙 Cycle Tracker", "✨ Wellness Hub"
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"<div class='disclaimer' style='margin-top:0;font-size:.68rem;'>{DISCLAIMER}</div>",
                unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
    <div class='welcome-banner'>
        <div class='welcome-tag'>Takulandilani</div>
        <div class='welcome-title'>Welcome — Umoyo is here<br>to support your journey.</div>
        <div class='welcome-sub'>Your intelligent PCOS health companion, ready to help.</div>
    </div>""", unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    logged_today = len(st.session_state.symptom_log.get(
        pd.Timestamp.now().strftime("%Y-%m-%d"), {}))
    for col, label, val, sub in [
        (c1, "Wellness Score", st.session_state.wellness_score, "out of 100"),
        (c2, "Cycle Day", "Day 14", "Estimated"),
        (c3, "Symptoms Today", logged_today, "logged today"),
        (c4, "Mood Entries", len(st.session_state.mood_log), "total tracked"),
    ]:
        col.markdown(f"""
        <div class='metric-card'>
            <div class='metric-label'>{label}</div>
            <div class='metric-value'>{val}</div>
            <div class='metric-sub'>{sub}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    left, right = st.columns([1, 1.1])

    with left:
        st.markdown("### Quick Actions")
        st.info("Use the sidebar to navigate to any section.")
        st.markdown("### Daily Insights")
        for tag, text in [
            ("Education", "Irregular cycles are one of the most common PCOS indicators. Tracking helps identify patterns."),
            ("Nutrition", "Anti-inflammatory foods like berries, leafy greens, and fatty fish support PCOS management."),
            ("Fitness", "Low-impact exercises like yoga and walking help regulate hormones naturally."),
        ]:
            st.markdown(f"""
            <div class='insight-card'>
                <span class='tag-rose'>{tag}</span>
                <p style='margin:6px 0 0;font-size:.82rem;color:#6B4A5E;line-height:1.5;'>{text}</p>
            </div>""", unsafe_allow_html=True)

    with right:
        st.markdown("### Ask Umoyo Now")
        last_msg = next(
            (m for m in reversed(st.session_state.messages) if m["role"] == "assistant"), None)
        if last_msg:
            preview = last_msg["content"][:300] + ("…" if len(last_msg["content"]) > 300 else "")
            st.markdown(f"""
            <div style='background:#fff;border:1px solid #EDD5E3;border-radius:14px;padding:1rem;margin-bottom:12px;'>
                <div style='display:flex;align-items:center;gap:10px;padding-bottom:8px;border-bottom:1px solid #F5EAF1;margin-bottom:8px;'>
                    <div style='width:32px;height:32px;border-radius:50%;background:linear-gradient(135deg,#E8849A,#C96080);display:flex;align-items:center;justify-content:center;font-size:14px;'>🌸</div>
                    <div>
                        <div style='font-family:Cormorant Garamond,serif;font-weight:700;font-size:.95rem;color:#9B3D5C;'>Umoyo</div>
                        <div style='font-size:.65rem;color:#6BAF8A;font-weight:600;'>● Online</div>
                    </div>
                </div>
                <div style='font-size:.85rem;color:#2D1A26;line-height:1.6;white-space:pre-wrap;'>{preview}</div>
            </div>""", unsafe_allow_html=True)

        st.markdown("**Suggested questions — click to ask:**")
        for q in SUGGESTED_QUESTIONS[:4]:
            if st.button(q, key=f"home_{q}", use_container_width=True):
                st.session_state.messages.append({"role": "user", "content": q})
                with st.chat_message("assistant"):
                    ph = st.empty()
                    reply = stream_claude(
                        [{"role": m["role"], "content": m["content"]}
                         for m in st.session_state.messages], ph)
                st.session_state.messages.append({"role": "assistant", "content": reply})
                st.rerun()

    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# AI COMPANION
# ══════════════════════════════════════════════════════════════════════════
elif page == "💬 AI Companion":
    st.markdown("## AI Companion")
    st.markdown("<p style='color:#9E7A8E;font-size:.85rem;margin-top:-12px;margin-bottom:16px;'>"
                "Ask me anything about PCOS, nutrition, fitness, or mental wellness.</p>",
                unsafe_allow_html=True)

    if not os.getenv("ANTHROPIC_API_KEY"):
        st.warning("⚠️ ANTHROPIC_API_KEY not found. Add it to your .env file and restart.", icon="🔑")

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if len(st.session_state.messages) == 1:
        st.markdown("**Try asking:**")
        cols = st.columns(3)
        for i, q in enumerate(SUGGESTED_QUESTIONS):
            with cols[i % 3]:
                if st.button(q, key=f"sug_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": q})
                    with st.chat_message("user"):
                        st.markdown(q)
                    with st.chat_message("assistant"):
                        ph = st.empty()
                        reply = stream_claude(
                            [{"role": m["role"], "content": m["content"]}
                             for m in st.session_state.messages], ph)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                    st.rerun()

    if prompt := st.chat_input("Ask Umoyo anything about PCOS…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            ph = st.empty()
            reply = stream_claude(
                [{"role": m["role"], "content": m["content"]}
                 for m in st.session_state.messages], ph)
        st.session_state.messages.append({"role": "assistant", "content": reply})

    if len(st.session_state.messages) > 1:
        if st.button("Clear conversation"):
            st.session_state.messages = [st.session_state.messages[0]]
            st.rerun()

    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# RISK ASSESSMENT
# ══════════════════════════════════════════════════════════════════════════
elif page == "📊 Risk Assessment":
    st.markdown("## PCOS Risk Assessment")
    st.markdown("<p style='color:#9E7A8E;font-size:.85rem;margin-top:-12px;'>"
                "Educational tool only — not a medical diagnosis. Always consult a healthcare professional.</p>",
                unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Your Profile")
        age    = st.number_input("Age", min_value=12, max_value=55, value=25)
        weight = st.number_input("Weight (kg)", min_value=30.0, max_value=200.0, value=65.0, step=0.5)
        height = st.number_input("Height (cm)", min_value=100.0, max_value=220.0, value=165.0, step=0.5)
        bmi    = weight / ((height / 100) ** 2)
        st.markdown(f"<div style='background:#FDE8EE;padding:8px 12px;border-radius:8px;"
                    f"font-size:.85rem;color:#9B3D5C;font-weight:600;margin-bottom:12px;'>"
                    f"Calculated BMI: {bmi:.1f}</div>", unsafe_allow_html=True)
        irregular = st.selectbox("Menstrual cycle", [0, 1],
                                 format_func=lambda x: "Regular" if x == 0 else "Irregular")
        family_history = st.checkbox("Family history of PCOS")
        exercise = st.selectbox("Exercise frequency",
                                ["Rarely / never", "1–2 times/week", "3–4 times/week", "Daily"])
        st.markdown("**Symptoms you experience:**")
        sym_opts = ["Irregular periods","Acne","Hair loss","Excess hair growth",
                    "Weight gain","Fatigue","Mood changes","Cravings"]
        selected_symptoms = []
        sc = st.columns(2)
        for i, s in enumerate(sym_opts):
            with sc[i % 2]:
                if st.checkbox(s, key=f"sym_{s}"):
                    selected_symptoms.append(s)
        run = st.button("Analyse My Profile", use_container_width=True)

    with col2:
        st.markdown("### Results")
        if run:
            inp = pd.DataFrame({"age":[age],"bmi":[bmi],"menstrual_irregularity":[irregular]})[feature_names]
            scaled = inp.copy()
            scaled[["age","bmi"]] = scaler.transform(scaled[["age","bmi"]])
            ml_score = model.predict_proba(scaled)[0][1] * 100
            bonus = (len(selected_symptoms) * 2) + (10 if family_history else 0)
            final = min(100, ml_score + bonus)
            if final >= 65:
                label, css, color = "High", "risk-high", "#C96080"
            elif final >= 35:
                label, css, color = "Moderate", "risk-mod", "#C5A070"
            else:
                label, css, color = "Low", "risk-low", "#6BAF8A"
            st.session_state.risk_result = dict(
                score=final, label=label, css=css, color=color,
                symptoms=selected_symptoms, family=family_history, exercise=exercise)

        r = st.session_state.risk_result
        if r:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=round(r["score"],1),
                title={"text":"PCOS Risk Index","font":{"color":"#9B3D5C","family":"Cormorant Garamond"}},
                gauge={"axis":{"range":[0,100],"tickcolor":"#9E7A8E"},
                       "bar":{"color":r["color"]},
                       "steps":[{"range":[0,35],"color":"#EAFAF0"},
                                 {"range":[35,65],"color":"#FFF8EC"},
                                 {"range":[65,100],"color":"#FDE8EE"}],
                       "threshold":{"line":{"color":r["color"],"width":4},
                                    "thickness":.75,"value":round(r["score"],1)}},
                number={"suffix":"%","font":{"color":r["color"]}},
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",height=260,
                              margin=dict(t=40,b=10,l=20,r=20),font={"family":"Lato"})
            st.plotly_chart(fig, use_container_width=True)
            st.markdown(f"<div class='{r['css']}'><strong style='font-size:1.1rem;color:{r['color']};'>"
                        f"{r['label']} Risk</strong><br>"
                        f"<span style='font-size:.82rem;color:#6B4A5E;'>Score: {r['score']:.1f} / 100</span></div>",
                        unsafe_allow_html=True)
            if r["symptoms"]:
                st.markdown("**Contributing factors:**")
                for s in r["symptoms"]:
                    st.markdown(f"- {s}")
            if st.button("Get AI Recommendations", key="ai_recs"):
                prompt = (f"PCOS risk score: {r['score']:.0f}% ({r['label']} risk). "
                          f"Symptoms: {', '.join(r['symptoms']) or 'none'}. "
                          f"Family history: {'yes' if r['family'] else 'no'}. "
                          f"Exercise: {r['exercise']}. "
                          "Give 4 specific, actionable wellness recommendations. "
                          "Be warm, supportive, evidence-based. Never diagnose.")
                with st.chat_message("assistant"):
                    ph = st.empty()
                    reply = stream_claude([{"role":"user","content":prompt}], ph)
                st.session_state.messages.append({"role":"assistant","content":reply})
            st.markdown("<div class='disclaimer'>This result is not a medical diagnosis. "
                        "Please consult a healthcare provider.</div>", unsafe_allow_html=True)
        else:
            st.info("Complete your profile on the left and click **Analyse My Profile**.")

# ══════════════════════════════════════════════════════════════════════════
# SYMPTOM TRACKER
# ══════════════════════════════════════════════════════════════════════════
elif page == "📅 Symptom Tracker":
    st.markdown("## Symptom Tracker")
    st.markdown("<p style='color:#9E7A8E;font-size:.85rem;margin-top:-12px;'>"
                "Track daily symptoms to identify patterns and trends.</p>",
                unsafe_allow_html=True)

    selected_date = st.date_input("Tracking date", value=pd.Timestamp.now())
    date_key = selected_date.strftime("%Y-%m-%d")

    SYMPTOMS = [("Irregular Periods","🗓️"),("Acne","💧"),("Hair Loss","🌬️"),
                ("Excess Hair Growth","🌿"),("Mood Changes","😔"),("Fatigue","😴"),
                ("Cravings","🍎"),("Poor Sleep","🌙"),("Weight Changes","⚖️")]
    LEVELS = ["None","Mild","Moderate","Severe"]

    day_log = st.session_state.symptom_log.get(date_key, {})
    cols = st.columns(3)
    for i, (sym, icon) in enumerate(SYMPTOMS):
        with cols[i % 3]:
            current = day_log.get(sym, "None")
            choice = st.select_slider(f"{icon} {sym}", options=LEVELS, value=current,
                                      key=f"sl_{date_key}_{sym}")
            if choice != current:
                if date_key not in st.session_state.symptom_log:
                    st.session_state.symptom_log[date_key] = {}
                st.session_state.symptom_log[date_key][sym] = choice

    st.markdown(f"---\n**Days tracked:** {len(st.session_state.symptom_log)}")

    if len(st.session_state.symptom_log) >= 2:
        st.markdown("### Symptom Trends")
        rows = []
        for d, syms in sorted(st.session_state.symptom_log.items()):
            for s, lv in syms.items():
                rows.append({"Date":d,"Symptom":s,"Level":LEVELS.index(lv)})
        if rows:
            df = pd.DataFrame(rows)
            pivot = df.pivot_table(index="Date", columns="Symptom", values="Level", fill_value=0)
            fig = go.Figure()
            for col in pivot.columns:
                fig.add_trace(go.Scatter(x=pivot.index, y=pivot[col],
                                         mode="lines+markers", name=col, line=dict(width=2)))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                yaxis=dict(tickvals=[0,1,2,3], ticktext=LEVELS, gridcolor="#F5EAF1"),
                xaxis=dict(gridcolor="#F5EAF1"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
                height=320, margin=dict(t=40,b=20,l=20,r=20))
            st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# CYCLE TRACKER
# ══════════════════════════════════════════════════════════════════════════
elif page == "🌙 Cycle Tracker":
    st.markdown("## Cycle Tracker")
    st.markdown("<p style='color:#9E7A8E;font-size:.85rem;margin-top:-12px;'>"
                "Predict your next cycles and estimated ovulation windows.</p>",
                unsafe_allow_html=True)

    cd = st.session_state.cycle_data
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Settings")
        lp = st.date_input("Last period start date", value=pd.Timestamp.now())
        cd["last_period"] = lp.strftime("%Y-%m-%d")
        cd["cycle_length"] = st.slider("Average cycle length (days)", 21, 45, cd["cycle_length"])
        cd["period_length"] = st.slider("Average period length (days)", 2, 10, cd["period_length"])
        st.session_state.cycle_data = cd
        st.info("PCOS often causes irregular cycles. These predictions are estimates.")

    with col2:
        st.markdown("### Predictions")
        start = pd.Timestamp(cd["last_period"])
        for i in range(1, 4):
            np_  = start + pd.Timedelta(days=cd["cycle_length"] * i)
            ep_  = np_   + pd.Timedelta(days=cd["period_length"])
            ov_  = np_   + pd.Timedelta(days=round(cd["cycle_length"] / 2) - 14)
            st.markdown(f"""
            <div class='insight-card'>
                <strong style='color:#9B3D5C;font-family:Cormorant Garamond,serif;font-size:1rem;'>Cycle {i}</strong><br>
                <span style='font-size:.82rem;color:#6B4A5E;'>
                🩸 Period: {np_.strftime('%d %b %Y')} – {ep_.strftime('%d %b %Y')}<br>
                ⭐ Est. Ovulation: {ov_.strftime('%d %b %Y')}
                </span>
            </div>""", unsafe_allow_html=True)

    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# WELLNESS HUB
# ══════════════════════════════════════════════════════════════════════════
elif page == "✨ Wellness Hub":
    st.markdown("## Wellness Hub")
    st.markdown("<p style='color:#9E7A8E;font-size:.85rem;margin-top:-12px;'>"
                "Mood tracking, fitness, and nutrition tailored for PCOS.</p>",
                unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["😊 Mood Journal","🏃 Fitness","🥗 Nutrition"])

    with tab1:
        st.markdown("### Daily Mood Check-In")
        MOODS = {"Great 😄":5,"Good 🙂":4,"Okay 😐":3,"Low 😔":2,"Difficult 😢":1}
        mood_choice = st.radio("How are you feeling today?", list(MOODS.keys()), horizontal=True)
        mood_note   = st.text_area("Journal entry (optional)", placeholder="How was your day?", height=80)
        if st.button("Log Mood", use_container_width=True):
            entry = {"date":pd.Timestamp.now().strftime("%d %b %Y"),
                     "mood":mood_choice,"score":MOODS[mood_choice],"note":mood_note}
            st.session_state.mood_log.insert(0, entry)
            st.session_state.wellness_score = min(
                100, int(st.session_state.wellness_score * 0.85 + MOODS[mood_choice] * 3))
            st.success("Mood logged!")

        if st.session_state.mood_log:
            st.markdown("### Recent Entries")
            for e in st.session_state.mood_log[:7]:
                note_html = (f"<p style='margin:4px 0 0;font-size:.8rem;color:#6B4A5E;'>{e['note']}</p>"
                             if e["note"] else "")
                st.markdown(f"""
                <div class='insight-card'>
                    <span class='tag-rose'>{e['date']}</span>
                    <strong style='margin-left:8px;color:#9B3D5C;'>{e['mood']}</strong>
                    {note_html}
                </div>""", unsafe_allow_html=True)
            if len(st.session_state.mood_log) >= 3:
                df_m = pd.DataFrame(reversed(st.session_state.mood_log[:14]))[["date","score"]]
                fig = go.Figure(go.Scatter(
                    x=df_m["date"], y=df_m["score"], mode="lines+markers",
                    line=dict(color="#E8849A",width=2), marker=dict(color="#9B3D5C",size=8),
                    fill="tozeroy", fillcolor="rgba(232,132,154,0.1)"))
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    yaxis=dict(range=[0,5.5],tickvals=[1,2,3,4,5],
                               ticktext=["Difficult","Low","Okay","Good","Great"],
                               gridcolor="#F5EAF1"),
                    xaxis=dict(gridcolor="#F5EAF1"),
                    height=220, margin=dict(t=10,b=20,l=20,r=20),
                    title=dict(text="Mood Trend",font=dict(color="#9B3D5C")))
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### PCOS-Friendly Fitness Plan")
        for name, dur, wtype, desc in [
            ("🚶 Morning Walk","15 min","Cardio",
             "A gentle 15-minute walk helps regulate blood sugar and insulin levels."),
            ("🧘 Yoga Flow","20 min","Flexibility",
             "Butterfly, Cobra, Supported Bridge poses support the endocrine system."),
            ("💪 Resistance Training","30 min","Strength",
             "Squats, lunges, resistance bands — improves insulin sensitivity."),
            ("🌬️ Deep Breathing","10 min","Mindfulness",
             "4-7-8 or box breathing to reduce cortisol, which worsens PCOS symptoms."),
            ("🚴 Low-Impact Cardio","25 min","Cardio",
             "Cycling or swimming — gentle on joints, effective for weight management."),
        ]:
            with st.expander(f"{name} · {dur} · {wtype}"):
                st.write(desc)
        st.markdown("---")
        if st.button("Generate My Weekly Plan with AI", use_container_width=True, key="gen_fitness"):
            with st.chat_message("assistant"):
                ph = st.empty()
                reply = stream_claude([{"role":"user","content":
                    "Create a gentle PCOS-friendly weekly workout plan with 5 days of activities. "
                    "Include duration and why each activity benefits PCOS. Be warm and encouraging."}], ph)
            st.session_state.messages.append({"role":"assistant","content":reply})

    with tab3:
        st.markdown("### PCOS Nutrition Guide")
        mc = st.columns(2)
        for i,(meal,name,ing) in enumerate([
            ("Breakfast","Berry Protein Smoothie","Berries, Greek yogurt, chia seeds, almond milk, spinach"),
            ("Lunch","Anti-Inflammatory Bowl","Quinoa, leafy greens, avocado, grilled salmon, olive oil"),
            ("Dinner","Mediterranean Plate","Grilled chicken, hummus, cucumber, cherry tomatoes, feta"),
            ("Snack","Hormone-Balancing Bites","Walnuts, pumpkin seeds, dark chocolate 70%+, apple slices"),
        ]):
            with mc[i % 2]:
                st.markdown(f"""
                <div class='insight-card'>
                    <span class='tag-rose'>{meal}</span>
                    <div style='font-weight:600;color:#2D1A26;margin:6px 0 2px;font-size:.9rem;'>{name}</div>
                    <div style='font-size:.78rem;color:#9E7A8E;'>{ing}</div>
                </div>""", unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("""
        <div style='background:#EEE6F8;border-radius:12px;padding:1rem;font-size:.85rem;color:#6B4A5E;'>
            <strong style='color:#9B3D5C;'>Hydration:</strong> Aim for 8–10 glasses of water daily.<br><br>
            <strong style='color:#9B3D5C;'>Favour:</strong> Leafy greens · Berries · Fatty fish · Legumes · Nuts &amp; seeds · Whole grains · Turmeric · Cinnamon<br><br>
            <strong style='color:#9B3D5C;'>Limit:</strong> Refined sugar · White bread/pasta · Processed foods · Excess alcohol &amp; caffeine
        </div>""", unsafe_allow_html=True)
        st.markdown("---")
        if st.button("Generate My 5-Day Meal Plan with AI", use_container_width=True, key="gen_meal"):
            with st.chat_message("assistant"):
                ph = st.empty()
                reply = stream_claude([{"role":"user","content":
                    "Create a 5-day PCOS-friendly meal plan with breakfast, lunch, dinner, and one snack each day. "
                    "Focus on anti-inflammatory, low-GI foods. Include a short note on why each day supports PCOS management."}], ph)
            st.session_state.messages.append({"role":"assistant","content":reply})

    st.markdown(f"<div class='disclaimer'>{DISCLAIMER}</div>", unsafe_allow_html=True)
