# 🏥 Hospital Queue Management System
### Complete Python + Streamlit Application — All 18 Features

---

## 📁 Project Structure

```
hospital_queue/
├── app.py              ← Main Streamlit application (all 18 features)
├── requirements.txt    ← Python dependencies
├── patient_data.csv    ← Auto-generated on first run (300 sample records)
└── emergency_log.csv   ← Created when emergencies are reported
```

---

## ⚙️ Setup & Installation

### Step 1 — Create virtual environment
```bash
python -m venv venv
source venv/bin/activate       # Linux / Mac
venv\Scripts\activate          # Windows
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the application
```bash
streamlit run app.py
```

The app opens at: **http://localhost:8501**

---

## 🗂️ All 18 Features — How Each Works

---

### Feature 1 — Patient Data Collection
**File/Code:** `generate_sample_data()` + CSV read/write  
**How it works:**
- Generates 300 synthetic patients on first launch and saves to `patient_data.csv`
- Data fields: `patient_id`, `age`, `department`, `arrival_time`, `wait_time_min`, `service_time_min`, `day_of_week`, `hour`
- Page "📋 Patient Data" lets you manually add new records via a form
- `@st.cache_data` caches the CSV load for performance

```python
def generate_sample_data(n=300):
    records = []
    for i in range(n):
        dept = random.choice(DEPARTMENTS)
        age = random.randint(5, 85)
        arrival = now - timedelta(hours=random.randint(0, 72))
        wait = random.randint(5, 120) + (age // 10) * 2
        records.append({...})
    return pd.DataFrame(records)
```

---

### Feature 2 — Dashboard Overview
**How it works:**
- Calculates `avg wait time`, `total patients`, `peak hour`, `busiest department` using Pandas
- Displays using `st.metric()` cards + horizontal bar chart

```python
avg_wait = round(df["wait_time_min"].mean(), 1)
peak_hour = int(df.groupby("hour").size().idxmax())
busiest_dept = df["department"].value_counts().idxmax()
```

---

### Feature 3 — Wait Time Analysis
**How it works:**
- Computes difference metrics: `wait_time_min`, `service_time_min`, `total_time`
- Filters long-wait patients (> 60 min)
- Shows histogram of wait distribution + avg wait by department bar chart

```python
df["total_time"] = df["wait_time_min"] + df["service_time_min"]
long_wait = df[df["wait_time_min"] > 60]
df.groupby("department")["wait_time_min"].mean()
```

---

### Feature 4 — Department Analysis
**How it works:**
- Groups by `department`, aggregates: count, avg_wait, avg_service, max_wait
- Side-by-side grouped bar chart shows Wait vs Service per department
- Highlights slowest department automatically

```python
dept_stats = df.groupby("department").agg(
    total_patients=("patient_id","count"),
    avg_wait=("wait_time_min","mean"),
    avg_service=("service_time_min","mean")
)
```

---

### Feature 5 — Peak Hour Detection
**How it works:**
- Uses `groupby("hour").size()` to count patients per hour
- Identifies peak hour with `idxmax()`
- Bar chart with peak hour highlighted in red

```python
hourly = df.groupby("hour").size().reset_index(name="patient_count")
peak = hourly.loc[hourly["patient_count"].idxmax()]
```

---

### Feature 6 — Trend Visualization
**How it works:**
- Tab 1: Line chart of avg wait time by hour (with shaded fill)
- Tab 2: Bar chart of patient count by day of week
- Uses Matplotlib via `st.pyplot()`

---

### Feature 7 — Wait Time Prediction (Random Forest ML)
**How it works:**
- `LabelEncoder` converts department name to integer
- Features: `age`, `hour`, `dept_enc`
- Target: `wait_time_min`
- 80/20 train-test split, Random Forest with 100 trees
- Interactive sliders for real-time prediction

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict:
pred_wait = model.predict([[age, hour, dept_enc]])[0]
```

---

### Feature 8 — Rush Load Prediction (Linear Regression)
**How it works:**
- Maps day names to integers (Monday=0 ... Sunday=6)
- Groups by day number, counts patients
- Linear Regression fits the trend
- Predicts patient count for any selected day

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_day, y_count)
predicted = model.predict([[day_num]])[0]
```

---

### Feature 9 — Insight Generation
**How it works:**
- Pre-computed + rule-based insights from data trends
- Checks: pct_long_wait, peak_hour, slow_dept, avg_wait
- Uses `st.expander()` to show each insight card

---

### Feature 10 — Emergency Reporting
**How it works:**
- `st.form()` collects: patient name, age, description, severity, department
- On submit: logs entry to `emergency_log.csv` (creates or appends)
- Shows colored alert badge based on severity level

```python
log_df.to_csv("emergency_log.csv", index=False)
st.error(f"🔴 EMERGENCY: {patient_name} | {severity}")
```

---

### Feature 11 — CPR Tutorial Module
**How it works:**
- 7-step CPR guide in `st.expander()` accordion cards
- Static instructional content with medically accurate steps
- Warning about professional certification

---

### Feature 12 — First Aid Guide
**How it works:**
- Dictionary-based content: 8 common emergencies with care tips
- Each in an expandable section
- Static instructional content displayed in the app UI

---

### Feature 13 — Smart Recommendation (Optional)
**How it works:**
- Text input for symptoms
- Keyword matching using Python string `.lower()` + `in` operator
- Maps keywords → department + urgency level

```python
if any(w in symptoms for w in ["chest","heart","cardiac"]):
    dept, urgency = "Cardiology", "CRITICAL"
```

---

### Feature 14 — Emergency Mode UI
**How it works:**
- Quick-access panel with emergency trigger button
- Shows contact numbers
- Links to CPR and First Aid sections

---

### Feature 15 — Resource Planning Insight
**How it works:**
- Identifies top 3 peak hours using `nlargest(3)`
- Calculates suggested staff = patients // 15 per hour
- Department-level staffing estimate = total patients // 30

```python
staff_needed = max(1, hourly[h] // 15)
```

---

### Feature 16 — KPI Metrics Cards
**How it works:**
- Uses `st.metric()` for live values with delta indicators
- Covers: today's patients, avg wait, emergencies, busiest dept, max wait, avg service
- Department comparison table

---

### Feature 17 — Integrated System Flow
**How it works:**
- ASCII flowchart showing the complete Data → Analysis → Prediction → Decision pipeline
- Documents how all 18 modules connect
- Rendered using `st.markdown()` with code block

---

### Feature 18 — Web-Based Deployment
**How it works:**
- Built entirely with Streamlit — runs on browser
- `streamlit run app.py` starts a local web server
- For cloud deployment: use **Streamlit Community Cloud** (free)

#### Deploy to Streamlit Cloud (Free):
```bash
# 1. Push project to GitHub
git init
git add .
git commit -m "Hospital Queue System"
git remote add origin https://github.com/YOUR_USERNAME/hospital-queue.git
git push -u origin main

# 2. Go to https://share.streamlit.io
# 3. Connect GitHub repo
# 4. Set main file: app.py
# 5. Click Deploy
```

---

## 🔧 Extending the Project

### Add a real database (SQLite):
```python
import sqlite3
conn = sqlite3.connect("hospital.db")
df.to_sql("patients", conn, if_exists="append", index=False)
df = pd.read_sql("SELECT * FROM patients", conn)
```

### Add authentication:
```bash
pip install streamlit-authenticator
```

### Add PDF reports:
```bash
pip install reportlab
```

### Upgrade ML models:
```python
from sklearn.ensemble import GradientBoostingRegressor
model = GradientBoostingRegressor(n_estimators=200)
```

---

## 📦 Full Requirements
```
streamlit>=1.28.0
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.7.0
scikit-learn>=1.2.0
joblib>=1.2.0
```

---

## ✅ Features Checklist

| # | Feature | Status |
|---|---------|--------|
| 1 | Patient Data Collection | ✅ |
| 2 | Dashboard Overview | ✅ |
| 3 | Wait Time Analysis | ✅ |
| 4 | Department Analysis | ✅ |
| 5 | Peak Hour Detection | ✅ |
| 6 | Trend Visualization | ✅ |
| 7 | Wait Time Prediction (RF) | ✅ |
| 8 | Rush Load Prediction (LR) | ✅ |
| 9 | Insight Generation | ✅ |
| 10 | Emergency Reporting | ✅ |
| 11 | CPR Tutorial Module | ✅ |
| 12 | First Aid Guide | ✅ |
| 13 | Smart Recommendation | ✅ |
| 14 | Emergency Mode UI | ✅ |
| 15 | Resource Planning | ✅ |
| 16 | KPI Metrics Cards | ✅ |
| 17 | Integrated System Flow | ✅ |
| 18 | Web-Based Deployment | ✅ |
