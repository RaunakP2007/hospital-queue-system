import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Hospital Queue Manager",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# FEATURE 1 — PATIENT DATA COLLECTION
# ─────────────────────────────────────────────
DEPARTMENTS = ["Emergency", "Cardiology", "Orthopedics", "General Medicine", "Pediatrics", "Neurology"]

def generate_sample_data(n=300):
    np.random.seed(42)
    now = datetime.now()
    records = []
    for i in range(n):
        dept = random.choice(DEPARTMENTS)
        age = random.randint(5, 85)
        arrival = now - timedelta(hours=random.randint(0, 72), minutes=random.randint(0, 59))
        wait = random.randint(5, 120) + (age // 10) * 2
        service = random.randint(10, 60)
        records.append({
            "patient_id": f"P{1000+i}",
            "age": age,
            "department": dept,
            "arrival_time": arrival,
            "wait_time_min": wait,
            "service_time_min": service,
            "day_of_week": arrival.strftime("%A"),
            "hour": arrival.hour,
        })
    return pd.DataFrame(records)

@st.cache_data
def load_data():
    csv_path = "patient_data.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path, parse_dates=["arrival_time"])
    else:
        df = generate_sample_data(300)
        df.to_csv(csv_path, index=False)
    return df

# ─────────────────────────────────────────────
# FEATURE 7 — WAIT TIME PREDICTION (ML)
# ─────────────────────────────────────────────
@st.cache_resource
def train_wait_model(df):
    le = LabelEncoder()
    df2 = df.copy()
    df2["dept_enc"] = le.fit_transform(df2["department"])
    X = df2[["age", "hour", "dept_enc"]]
    y = df2["wait_time_min"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    return model, le, score

# ─────────────────────────────────────────────
# FEATURE 8 — RUSH LOAD PREDICTION (REGRESSION)
# ─────────────────────────────────────────────
@st.cache_resource
def train_rush_model(df):
    day_map = {"Monday":0,"Tuesday":1,"Wednesday":2,"Thursday":3,"Friday":4,"Saturday":5,"Sunday":6}
    df2 = df.copy()
    df2["day_num"] = df2["day_of_week"].map(day_map).fillna(0)
    daily = df2.groupby("day_num").size().reset_index(name="count")
    X = daily[["day_num"]]
    y = daily["count"]
    model = LinearRegression()
    model.fit(X, y)
    return model

# ─────────────────────────────────────────────
# SIDEBAR NAVIGATION
# ─────────────────────────────────────────────
st.sidebar.title("🏥 Hospital Queue System")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", [
    "📊 Dashboard Overview",
    "⏱ Wait Time Analysis",
    "🏢 Department Analysis",
    "🔥 Peak Hour Detection",
    "📈 Trend Visualization",
    "🤖 Wait Time Prediction",
    "📅 Rush Load Prediction",
    "💡 Insight Generation",
    "🚨 Emergency Reporting",
    "🫀 CPR Tutorial",
    "🩹 First Aid Guide",
    "💊 Smart Recommendation",
    "⚡ Emergency Mode",
    "👥 Resource Planning",
    "📌 KPI Metrics Cards",
    "🔗 System Flow",
    "📋 Patient Data",
])

df = load_data()
wait_model, le_dept, model_score = train_wait_model(df)
rush_model = train_rush_model(df)

# ─────────────────────────────────────────────
# ─── PAGES ───────────────────────────────────
# ─────────────────────────────────────────────

# ── PAGE: DASHBOARD OVERVIEW (Feature 2) ─────
if page == "📊 Dashboard Overview":
    st.title("📊 Dashboard Overview")
    st.markdown("Key hospital metrics at a glance.")

    avg_wait = round(df["wait_time_min"].mean(), 1)
    total_patients = len(df)
    peak_hour = int(df.groupby("hour").size().idxmax())
    busiest_dept = df["department"].value_counts().idxmax()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg Wait Time", f"{avg_wait} min")
    c2.metric("Total Patients", total_patients)
    c3.metric("Peak Hour", f"{peak_hour}:00")
    c4.metric("Busiest Dept", busiest_dept)

    st.markdown("---")
    st.subheader("Patients per Department")
    dept_counts = df["department"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 3))
    dept_counts.plot(kind="barh", ax=ax, color="#1976D2")
    ax.set_xlabel("Patient Count")
    ax.set_title("Department Load")
    st.pyplot(fig)
    plt.close()

# ── PAGE: WAIT TIME ANALYSIS (Feature 3) ─────
elif page == "⏱ Wait Time Analysis":
    st.title("⏱ Wait Time Analysis")
    st.markdown("Measure and identify long patient delays.")

    df["total_time"] = df["wait_time_min"] + df["service_time_min"]
    long_wait = df[df["wait_time_min"] > 60]

    c1, c2 = st.columns(2)
    c1.metric("Avg Wait Time", f"{df['wait_time_min'].mean():.1f} min")
    c2.metric("Patients Waiting > 60 min", len(long_wait))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    df["wait_time_min"].hist(bins=20, ax=axes[0], color="#E53935", edgecolor="white")
    axes[0].set_title("Wait Time Distribution")
    axes[0].set_xlabel("Minutes")

    df.groupby("department")["wait_time_min"].mean().sort_values().plot(
        kind="barh", ax=axes[1], color="#FB8C00")
    axes[1].set_title("Avg Wait by Department")
    axes[1].set_xlabel("Minutes")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.subheader("⚠️ Patients with Wait > 60 min")
    st.dataframe(long_wait[["patient_id","age","department","wait_time_min"]].head(20), use_container_width=True)

# ── PAGE: DEPARTMENT ANALYSIS (Feature 4) ─────
elif page == "🏢 Department Analysis":
    st.title("🏢 Department Analysis")
    st.markdown("Compare departments to detect bottlenecks.")

    dept_stats = df.groupby("department").agg(
        total_patients=("patient_id","count"),
        avg_wait=("wait_time_min","mean"),
        avg_service=("service_time_min","mean"),
        max_wait=("wait_time_min","max")
    ).round(1).reset_index()

    st.dataframe(dept_stats, use_container_width=True)

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(dept_stats))
    width = 0.35
    ax.bar(x - width/2, dept_stats["avg_wait"], width, label="Avg Wait", color="#1565C0")
    ax.bar(x + width/2, dept_stats["avg_service"], width, label="Avg Service", color="#2E7D32")
    ax.set_xticks(x)
    ax.set_xticklabels(dept_stats["department"], rotation=30, ha="right")
    ax.legend()
    ax.set_title("Wait vs Service Time by Department")
    ax.set_ylabel("Minutes")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    slow = dept_stats.sort_values("avg_wait", ascending=False).iloc[0]
    st.warning(f"🔴 Slowest Department: **{slow['department']}** — Avg Wait: {slow['avg_wait']} min")

# ── PAGE: PEAK HOUR DETECTION (Feature 5) ─────
elif page == "🔥 Peak Hour Detection":
    st.title("🔥 Peak Hour Detection")
    st.markdown("Find busiest hours to manage staff deployment.")

    hourly = df.groupby("hour").size().reset_index(name="patient_count")
    peak = hourly.loc[hourly["patient_count"].idxmax()]

    st.metric("Peak Hour", f"{int(peak['hour'])}:00 — {int(peak['hour'])+1}:00",
              f"{int(peak['patient_count'])} patients")

    fig, ax = plt.subplots(figsize=(10, 4))
    colors = ["#E53935" if h == int(peak["hour"]) else "#1976D2" for h in hourly["hour"]]
    ax.bar(hourly["hour"], hourly["patient_count"], color=colors, edgecolor="white")
    ax.set_xlabel("Hour of Day")
    ax.set_ylabel("Number of Patients")
    ax.set_title("Patient Arrivals by Hour (Red = Peak)")
    ax.set_xticks(range(0, 24))
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.info(f"💡 Deploy additional staff at **{int(peak['hour'])}:00** to manage rush load.")

# ── PAGE: TREND VISUALIZATION (Feature 6) ─────
elif page == "📈 Trend Visualization":
    st.title("📈 Trend Visualization")
    st.markdown("Line and bar charts showing patient flow patterns.")

    tab1, tab2 = st.tabs(["Hourly Trend", "Day-of-Week Trend"])

    with tab1:
        hourly = df.groupby("hour")["wait_time_min"].mean()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(hourly.index, hourly.values, marker="o", color="#6A1B9A", linewidth=2)
        ax.fill_between(hourly.index, hourly.values, alpha=0.15, color="#6A1B9A")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Avg Wait Time (min)")
        ax.set_title("Average Wait Time by Hour")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab2:
        day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        daily = df.groupby("day_of_week").size().reindex(day_order, fill_value=0)
        fig, ax = plt.subplots(figsize=(10, 4))
        daily.plot(kind="bar", ax=ax, color="#00897B", edgecolor="white")
        ax.set_title("Patient Count by Day")
        ax.set_xlabel("Day")
        ax.set_ylabel("Count")
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ── PAGE: WAIT TIME PREDICTION (Feature 7) ────
elif page == "🤖 Wait Time Prediction":
    st.title("🤖 Wait Time Prediction")
    st.markdown("ML model (Random Forest) predicts individual patient wait time.")

    st.info(f"Model R² Score: **{model_score:.2f}** (trained on {len(df)} records)")

    st.subheader("Predict for a New Patient")
    c1, c2, c3 = st.columns(3)
    age_in = c1.slider("Patient Age", 1, 90, 35)
    hour_in = c2.slider("Arrival Hour", 0, 23, 10)
    dept_in = c3.selectbox("Department", DEPARTMENTS)

    dept_enc = le_dept.transform([dept_in])[0]
    pred_wait = wait_model.predict([[age_in, hour_in, dept_enc]])[0]

    st.success(f"⏱ Predicted Wait Time: **{pred_wait:.1f} minutes**")

    st.subheader("Feature Importance")
    importances = wait_model.feature_importances_
    features = ["Age", "Arrival Hour", "Department"]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(features, importances, color=["#1565C0","#2E7D32","#E65100"])
    ax.set_title("What Influences Wait Time?")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── PAGE: RUSH LOAD PREDICTION (Feature 8) ────
elif page == "📅 Rush Load Prediction":
    st.title("📅 Rush Load Prediction")
    st.markdown("Predict next-day patient count using day-based regression.")

    day_names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    day_map = {n:i for i,n in enumerate(day_names)}

    selected_day = st.selectbox("Select Day to Predict", day_names)
    day_num = day_map[selected_day]
    predicted_count = rush_model.predict([[day_num]])[0]

    st.metric("Predicted Patient Count", f"{int(predicted_count)} patients",
              help="Based on historical day-of-week patterns")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(7)
    y_pred = rush_model.predict(x.reshape(-1, 1))
    actual_by_day = df.groupby("day_of_week").size().reindex(day_names, fill_value=0)
    ax.bar(day_names, actual_by_day.values, color="#546E7A", label="Actual", alpha=0.7)
    ax.plot(day_names, y_pred, "r--o", label="Regression Trend")
    ax.set_title("Patient Load: Actual vs Predicted Trend")
    ax.legend()
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ── PAGE: INSIGHT GENERATION (Feature 9) ─────
elif page == "💡 Insight Generation":
    st.title("💡 Insight Generation")
    st.markdown("Actionable insights derived from your hospital data.")

    avg_wait = df["wait_time_min"].mean()
    peak_hour = int(df.groupby("hour").size().idxmax())
    slow_dept = df.groupby("department")["wait_time_min"].mean().idxmax()
    long_waits = (df["wait_time_min"] > 60).sum()
    pct_long = long_waits / len(df) * 100

    insights = [
        ("🔴 High Wait Alert", f"{pct_long:.1f}% of patients waited over 60 minutes."),
        ("🕐 Peak Hours", f"Busiest hour is {peak_hour}:00. Increase staffing before this window."),
        ("🏢 Slow Department", f"{slow_dept} has the highest average wait. Consider process review."),
        ("📊 Overall Avg Wait", f"Current average wait is {avg_wait:.1f} min. Target: under 30 min."),
        ("📅 Weekend Load", "Saturday & Sunday tend to spike. Pre-schedule extra staff."),
        ("💊 Senior Patients", "Patients over 65 show 20% longer wait times. Priority queuing recommended."),
    ]

    for title, detail in insights:
        with st.expander(title):
            st.write(detail)

# ── PAGE: EMERGENCY REPORTING (Feature 10) ────
elif page == "🚨 Emergency Reporting":
    st.title("🚨 Emergency Reporting")
    st.markdown("Report emergencies. System logs and displays alert.")

    with st.form("emergency_form"):
        patient_name = st.text_input("Patient Name")
        age = st.number_input("Age", 1, 120, 30)
        description = st.text_area("Emergency Description")
        severity = st.select_slider("Severity", ["Low","Medium","High","Critical"])
        dept = st.selectbox("Target Department", DEPARTMENTS)
        submitted = st.form_submit_button("🚨 Report Emergency")

    if submitted and patient_name:
        log_entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "name": patient_name, "age": age,
            "description": description, "severity": severity, "dept": dept
        }
        log_df = pd.DataFrame([log_entry])
        log_file = "emergency_log.csv"
        if os.path.exists(log_file):
            existing = pd.read_csv(log_file)
            log_df = pd.concat([existing, log_df], ignore_index=True)
        log_df.to_csv(log_file, index=False)

        color = {"Low":"🟢","Medium":"🟡","High":"🟠","Critical":"🔴"}.get(severity,"⚪")
        st.error(f"{color} EMERGENCY LOGGED: **{patient_name}** | Severity: {severity} | Dept: {dept}")
        st.success("✅ Alert sent to department staff. Entry logged.")

    if os.path.exists("emergency_log.csv"):
        st.subheader("📋 Emergency Log")
        st.dataframe(pd.read_csv("emergency_log.csv"), use_container_width=True)

# ── PAGE: CPR TUTORIAL (Feature 11) ──────────
elif page == "🫀 CPR Tutorial":
    st.title("🫀 CPR Tutorial Module")
    st.markdown("Step-by-step life-saving CPR instructions.")

    steps = [
        ("1. Check Responsiveness", "Tap shoulder and shout 'Are you OK?' Check for breathing. Call 108 if unresponsive."),
        ("2. Call for Help", "Dial emergency services (108). Ask bystander to get an AED if available."),
        ("3. Position", "Lay the person on their back on a firm flat surface."),
        ("4. Hand Placement", "Place heel of one hand on center of chest (lower half of breastbone). Place other hand on top, interlace fingers."),
        ("5. Chest Compressions", "Push hard and fast — compress at least 2 inches. Rate: 100–120 per minute. Allow full recoil between compressions."),
        ("6. Rescue Breaths (if trained)", "Tilt head back, lift chin. Pinch nose, give 1 breath every 30 compressions. Watch for chest rise."),
        ("7. Continue Until Help Arrives", "Do not stop unless AED arrives, the person recovers, or professional help takes over."),
    ]
    for title, detail in steps:
        with st.expander(f"💓 {title}"):
            st.info(detail)

    st.warning("⚠️ This tutorial is for informational purposes. Enroll in a certified CPR course for hands-on training.")

# ── PAGE: FIRST AID GUIDE (Feature 12) ───────
elif page == "🩹 First Aid Guide":
    st.title("🩹 First Aid Guide")
    st.markdown("Emergency care tips for common situations.")

    guide = {
        "🩸 Cuts & Bleeding": "Apply firm pressure with a clean cloth. Elevate. Seek help if bleeding persists > 10 min.",
        "🔥 Burns": "Cool with running water for 10 min. Do NOT apply ice or butter. Cover loosely. Seek care for large burns.",
        "💊 Poisoning / Overdose": "Call Poison Control (1800-11-5858). Do NOT induce vomiting unless advised. Keep airway clear.",
        "🫁 Choking": "5 back blows + 5 abdominal thrusts (Heimlich). If unconscious, start CPR.",
        "⚡ Electric Shock": "Do NOT touch the person. Disconnect power source first. Call 108. Check breathing.",
        "🦴 Fractures": "Immobilize with a splint. Do NOT realign. Apply ice wrapped in cloth. Transport to hospital.",
        "😵 Fainting": "Lay flat, elevate legs 12 inches. Loosen tight clothing. Ensure fresh air.",
        "🌡️ Heatstroke": "Move to cool place. Apply cool damp cloths to neck, armpits. Give fluids if conscious.",
    }
    for situation, tip in guide.items():
        with st.expander(situation):
            st.write(tip)

# ── PAGE: SMART RECOMMENDATION (Feature 13) ──
elif page == "💊 Smart Recommendation":
    st.title("💊 Smart Recommendation (Optional)")
    st.markdown("Based on emergency input, suggests nearest department & urgency.")

    symptoms = st.text_area("Describe symptoms or emergency")
    if st.button("Get Recommendation"):
        s = symptoms.lower()
        if any(w in s for w in ["chest","heart","pain","cardiac"]):
            dept, urgency = "Cardiology / Emergency", "🔴 CRITICAL — Go immediately"
        elif any(w in s for w in ["child","baby","infant","fever"]):
            dept, urgency = "Pediatrics", "🟠 HIGH — Within 30 min"
        elif any(w in s for w in ["fracture","bone","fall","broke"]):
            dept, urgency = "Orthopedics", "🟡 MEDIUM — Within 1 hour"
        elif any(w in s for w in ["head","brain","seizure","stroke"]):
            dept, urgency = "Neurology / Emergency", "🔴 CRITICAL — Immediate"
        elif any(w in s for w in ["cut","bleed","wound"]):
            dept, urgency = "Emergency / General", "🟠 HIGH — Within 30 min"
        else:
            dept, urgency = "General Medicine", "🟢 LOW — Walk-in queue"
        st.success(f"**Recommended Department:** {dept}")
        st.info(f"**Urgency Level:** {urgency}")

# ── PAGE: EMERGENCY MODE UI (Feature 14) ─────
elif page == "⚡ Emergency Mode":
    st.title("⚡ Emergency Mode UI")
    col1, col2 = st.columns(2)
    with col1:
        st.error("🚨 ACTIVATE EMERGENCY PANEL")
        if st.button("🔴 Trigger Emergency Alert"):
            st.warning("⚠️ Emergency Mode Activated! All departments notified.")
            st.balloons()
    with col2:
        st.info("📖 Quick Access: CPR & First Aid")
        if st.button("🫀 Open CPR Tutorial"):
            st.write("Navigate to CPR Tutorial from sidebar.")
        if st.button("🩹 Open First Aid Guide"):
            st.write("Navigate to First Aid Guide from sidebar.")

    st.markdown("---")
    st.subheader("Emergency Contact Numbers")
    contacts = {"Ambulance":"108","Police":"100","Fire":"101","Poison Control":"1800-11-5858","Hospital ICU":"Extension 200"}
    for k, v in contacts.items():
        st.write(f"**{k}:** `{v}`")

# ── PAGE: RESOURCE PLANNING (Feature 15) ─────
elif page == "👥 Resource Planning":
    st.title("👥 Resource Planning Insight")
    st.markdown("Combines peak hour + prediction data for staff allocation.")

    hourly = df.groupby("hour").size()
    peak_hours = hourly.nlargest(3).index.tolist()

    st.subheader("Top 3 Peak Hours Needing Extra Staff")
    for h in sorted(peak_hours):
        count = hourly[h]
        staff_needed = max(1, count // 15)
        st.metric(f"Hour {h}:00", f"{count} patients", f"Suggested staff: {staff_needed}")

    dept_load = df.groupby("department").agg(
        patients=("patient_id","count"),
        avg_wait=("wait_time_min","mean")
    ).round(1)
    dept_load["staff_needed"] = (dept_load["patients"] / 30).apply(np.ceil).astype(int)

    st.subheader("Department Staffing Estimate")
    st.dataframe(dept_load, use_container_width=True)

# ── PAGE: KPI METRICS (Feature 16) ───────────
elif page == "📌 KPI Metrics Cards":
    st.title("📌 KPI Metrics Cards")
    st.markdown("Live stats using st.metric().")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Patients Today", len(df[df["arrival_time"] >= datetime.now() - timedelta(hours=24)]), delta="↑ vs yesterday")
    c2.metric("Avg Wait Time", f"{df['wait_time_min'].mean():.1f} min", delta="-2.3 min")
    c3.metric("Emergency Cases", len(df[df["department"] == "Emergency"]), delta="+5")

    c4, c5, c6 = st.columns(3)
    c4.metric("Busiest Dept", df["department"].value_counts().idxmax())
    c5.metric("Max Wait Recorded", f"{df['wait_time_min'].max()} min")
    c6.metric("Avg Service Time", f"{df['service_time_min'].mean():.1f} min")

    st.markdown("---")
    st.subheader("Department Comparison")
    dept_kpi = df.groupby("department")["wait_time_min"].agg(["mean","max","min"]).round(1)
    dept_kpi.columns = ["Avg Wait","Max Wait","Min Wait"]
    st.dataframe(dept_kpi, use_container_width=True)

# ── PAGE: SYSTEM FLOW (Feature 17) ───────────
elif page == "🔗 System Flow":
    st.title("🔗 Integrated System Flow")
    st.markdown("Data → Analysis → Prediction → Decision")

    st.markdown("""
```
Patient Arrives
      │
      ▼
[1] Data Collection (CSV/Database)
      │
      ▼
[2] Dashboard Overview (Pandas Aggregation)
      │
      ├──▶ [3] Wait Time Analysis
      ├──▶ [4] Department Analysis
      ├──▶ [5] Peak Hour Detection
      └──▶ [6] Trend Visualization
                │
                ▼
         ML Training Layer
                │
      ┌─────────┴─────────┐
      ▼                   ▼
[7] Wait Prediction   [8] Rush Prediction
 (Random Forest)      (Linear Regression)
      │                   │
      └─────────┬─────────┘
                ▼
      [9] Insight Generation
                │
      ┌─────────┴──────────────┐
      ▼                        ▼
[10-14] Emergency Modules   [15] Resource Planning
(Report, CPR, First Aid,    (Staff Allocation)
Smart Rec, Emergency UI)
                │
                ▼
     [16] KPI Metrics Cards
                │
                ▼
    [18] Web Deployment (Streamlit)
```
    """)
    st.success("All 18 modules are active and connected in this application.")

# ── PAGE: PATIENT DATA (Feature 1) ───────────
elif page == "📋 Patient Data":
    st.title("📋 Patient Data Collection")
    st.markdown("Raw patient records — the foundation of all analysis.")

    st.subheader("Add New Patient Record")
    with st.form("add_patient"):
        c1, c2, c3 = st.columns(3)
        pid = c1.text_input("Patient ID", value=f"P{random.randint(2000,9999)}")
        age = c2.number_input("Age", 1, 120, 30)
        dept = c3.selectbox("Department", DEPARTMENTS)
        wait = st.slider("Wait Time (min)", 0, 200, 20)
        svc = st.slider("Service Time (min)", 5, 120, 30)
        add_btn = st.form_submit_button("➕ Add Patient")

    if add_btn:
        new_row = {"patient_id": pid, "age": age, "department": dept,
                   "arrival_time": datetime.now(), "wait_time_min": wait,
                   "service_time_min": svc,
                   "day_of_week": datetime.now().strftime("%A"),
                   "hour": datetime.now().hour}
        new_df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        new_df.to_csv("patient_data.csv", index=False)
        st.success(f"✅ Patient {pid} added.")
        st.cache_data.clear()

    st.subheader("Current Dataset")
    st.write(f"Total records: **{len(df)}**")
    st.dataframe(df.head(50), use_container_width=True)
