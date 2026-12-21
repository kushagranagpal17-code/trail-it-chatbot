import streamlit as st
import pandas as pd
from datetime import date, timedelta
import json

st.set_page_config(page_title="Lenskart | Leadership Tracker", page_icon="◈", layout="wide")

FUNCTIONS = ["Marketing", "Sales", "Product", "Technology", "Operations", "Finance", "HR", "Customer Experience"]
STATUSES = ["On track", "At risk", "Blocked", "Completed"]
STATUS_COLORS = {
    "On track": "#16865b",
    "At risk": "#d97706",
    "Blocked": "#dc2626",
    "Completed": "#64748b",
}

SAMPLE = [
    dict(id="MKT-014", function="Marketing", project="Diwali vision-care campaign", owner="Aarav Mehta", status="At risk", progress=62, due=date.today()+timedelta(days=3), update="Regional creative approvals are taking longer than planned; media booking window is tightening.", flag="Approval dependency", impact="High", next_steps="1. Escalate pending creative approvals to regional heads today. 2. Lock a minimum viable creative set for media booking. 3. Reconfirm the media plan and revised launch milestones."),
    dict(id="SAL-008", function="Sales", project="North India store expansion", owner="Priya Nair", status="On track", progress=78, due=date.today()+timedelta(days=12), update="Site pipeline is healthy; 6 of 8 priority locations have commercial sign-off.", flag="", impact="Medium", next_steps="Close commercial sign-off for the remaining two locations and confirm launch readiness owners."),
    dict(id="PRD-021", function="Product", project="AI-powered frame recommendation v2", owner="Rohan Kapoor", status="Blocked", progress=45, due=date.today()+timedelta(days=5), update="Model evaluation is waiting on a clean catalogue attribute feed from Technology.", flag="Cross-functional dependency", impact="High", next_steps="1. Assign a Technology owner to deliver the missing catalogue fields. 2. Agree a minimum acceptable data schema with Product. 3. Resume model evaluation against a validated sample feed and reset the milestone if needed."),
    dict(id="TEC-017", function="Technology", project="Checkout performance upgrade", owner="Neha Shah", status="At risk", progress=70, due=date.today()+timedelta(days=4), update="Load testing found a payment gateway timeout under peak traffic; vendor fix ETA is not confirmed.", flag="Vendor dependency", impact="High", next_steps="1. Open a priority incident with the payment gateway vendor and request a dated fix plan. 2. Run a mitigation test using retry and timeout tuning. 3. Re-run peak-load tests before approving release."),
    dict(id="OPS-011", function="Operations", project="Store inventory accuracy drive", owner="Kabir Sethi", status="On track", progress=81, due=date.today()+timedelta(days=9), update="Cycle counts completed in 42 of 50 pilot stores; variance is trending down.", flag="", impact="Medium", next_steps="Complete the remaining eight store counts and publish the variance trend with corrective actions."),
    dict(id="FIN-006", function="Finance", project="Q3 contribution margin review", owner="Ishita Rao", status="Completed", progress=100, due=date.today()-timedelta(days=1), update="Business-unit inputs reconciled and leadership pack circulated.", flag="", impact="Low", next_steps="Archive the approved pack and capture key learnings for the next review cycle."),
    dict(id="HR-013", function="HR", project="Optometrist hiring sprint", owner="Dev Malhotra", status="At risk", progress=38, due=date.today()+timedelta(days=7), update="Offer acceptance is below plan in two priority cities; revised sourcing mix proposed.", flag="Capacity risk", impact="Medium", next_steps="1. Review declined offers by city and identify the top drivers. 2. Activate referrals and targeted local sourcing. 3. Revisit compensation or joining timelines for critical vacancies."),
    dict(id="CX-009", function="Customer Experience", project="Returns and exchanges simplification", owner="Sara Thomas", status="On track", progress=66, due=date.today()+timedelta(days=14), update="New return journey tested with 120 customers; final policy review is underway.", flag="", impact="Medium", next_steps="Complete policy review, incorporate pilot feedback and agree the rollout checklist with store teams."),
]

def safe_records(raw):
    """Normalize arbitrary user input; malformed/empty records never crash the dashboard."""
    if not isinstance(raw, list):
        return []
    clean = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        try:
            function = str(item.get("function") or "Unassigned").strip()[:60]
            status = str(item.get("status") or "At risk").strip()
            if status not in STATUSES:
                status = "At risk"
            progress = max(0, min(100, int(float(item.get("progress", 0) or 0))))
            due_raw = item.get("due")
            try:
                due = pd.to_datetime(due_raw).date() if due_raw else date.today()+timedelta(days=7)
            except Exception:
                due = date.today()+timedelta(days=7)
            clean.append({
                "id": str(item.get("id") or f"NEW-{i+1}")[:30],
                "function": function,
                "project": str(item.get("project") or "Untitled workstream").strip()[:120],
                "owner": str(item.get("owner") or "Unassigned").strip()[:80],
                "status": status,
                "progress": progress,
                "due": due,
                "update": str(item.get("update") or "No update supplied. Follow-up required.")[:500],
                "flag": str(item.get("flag") or "")[:100],
                "impact": str(item.get("impact") or "Medium"),
                "next_steps": str(item.get("next_steps") or "1. Confirm the root cause and accountable owner. 2. Agree a dated recovery action. 3. Review progress at the next weekly check-in.")[:800],
            })
        except Exception:
            continue
    return clean

def attention_score(r):
    score = {"Blocked": 100, "At risk": 75, "On track": 15, "Completed": 0}.get(r["status"], 50)
    days = (r["due"] - date.today()).days
    if days < 0: score += 25
    elif days <= 3: score += 18
    elif days <= 7: score += 8
    if r["impact"] == "High": score += 10
    if r["flag"]: score += 5
    return score

if "records" not in st.session_state:
    st.session_state.records = safe_records(SAMPLE)

st.markdown("""
<style>
.block-container{padding-top:1.6rem;max-width:1500px}
.hero{background:linear-gradient(115deg,#101d3b,#263f72);padding:25px 30px;border-radius:16px;color:white;margin-bottom:18px}
.hero h1{color:white;margin:0;font-size:2rem}.hero p{color:#d7e1f5;margin:7px 0 0}
.metric{background:#f5f7fb;border:1px solid #e5eaf2;padding:14px 16px;border-radius:12px}
.metric small{color:#64748b}.metric strong{display:block;font-size:1.8rem;color:#14213d}
.risk{border-left:4px solid #dc6b45;padding:13px 15px;background:#fff8f5;border-radius:8px;margin:10px 0}
.muted{color:#64748b;font-size:.88rem}
.project-card{padding:12px 14px;border-radius:9px;margin:7px 0;border:1px solid #e5e7eb}
.project-card .meta{font-size:.85rem;color:#475569}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>◈ Lenskart | Leadership Execution Hub</h1><p>One operating picture across eight functions · Weekly review · Sample data for demonstration</p></div>', unsafe_allow_html=True)

records = safe_records(st.session_state.records)
df = pd.DataFrame(records)
if df.empty:
    st.warning("No usable updates yet. Add a workstream below or restore the sample data. The dashboard is safe to use with empty input.")
    df = pd.DataFrame(columns=["id","function","project","owner","status","progress","due","update","flag","impact","next_steps"])

total = len(df)
at_risk = int(df["status"].isin(["At risk","Blocked"]).sum()) if total else 0
blocked = int((df["status"]=="Blocked").sum()) if total else 0
avg = round(float(df["progress"].mean())) if total else 0

m1,m2,m3 = st.columns(3)
for col, label, value in [(m1,"TOTAL WORKSTREAMS",total),(m2,"NEED ATTENTION",at_risk),(m3,"AVERAGE PROGRESS",f"{avg}%")]:
    with col: st.markdown(f'<div class="metric"><small>{label}</small><strong>{value}</strong></div>',unsafe_allow_html=True)

st.write("")
left,right = st.columns([1.55,1])
with left:
    st.subheader("Leadership view")
    st.caption("Three highest-priority items ranked by status, deadline pressure, impact and risk flags.")
    ranked = sorted(records, key=attention_score, reverse=True)[:3]
    if not ranked:
        st.info("Nothing to rank yet. Add a workstream to populate this view.")
    for r in ranked:
        color = STATUS_COLORS.get(r["status"], "#64748b")
        st.markdown(
            f'<div class="risk" style="border-left-color:{color}">'
            f'<b>{r["project"]}</b> <span style="float:right;color:{color};font-weight:700">{r["status"]}</span><br>'
            f'<span class="muted">{r["function"]} · {r["owner"]} · Due {r["due"].strftime("%d %b")}</span><br>'
            f'{r["update"]}<br><span class="muted">Flag: {r["flag"] or "None"} · Impact: {r["impact"]} · {r["progress"]}% complete</span>'
            f'</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("**Recommended next steps**")
            st.write(r["next_steps"])
with right:
    st.subheader("Projects by status")
    chart_function = st.selectbox("Filter chart by function", ["All functions"] + FUNCTIONS, key="chart_function")
    chart_df = df.copy()
    if total and chart_function != "All functions":
        chart_df = chart_df[chart_df["function"] == chart_function]
    if len(chart_df):
        status_counts = chart_df["status"].value_counts().reindex(STATUSES, fill_value=0)
        st.bar_chart(status_counts, color="#355c9a")
        st.caption(f"{len(chart_df)} project(s) · {chart_function}")
    else:
        st.info("No projects for this function yet.")

st.divider()
st.subheader("Function updates")
f1,f2 = st.columns([1,1])
with f1:
    selected_function = st.selectbox("Filter projects by function", ["All functions"] + sorted(df["function"].dropna().unique().tolist()) if total else ["All functions"])
with f2:
    selected_status = st.selectbox("Filter projects by status", ["All statuses"] + STATUSES)
view = df.copy()
if total and selected_function != "All functions": view = view[view.function == selected_function]
if total and selected_status != "All statuses": view = view[view.status == selected_status]
if len(view):
    for _, r in view.iterrows():
        color = STATUS_COLORS.get(r["status"], "#64748b")
        st.markdown(
            f'<div class="project-card" style="border-left:5px solid {color};background:{color}0D">'
            f'<b>{r["project"]}</b> <span style="float:right;color:{color};font-weight:700">{r["status"]}</span><br>'
            f'<span class="meta">{r["function"]} · {r["owner"]} · Due {r["due"].strftime("%d %b %Y")} · {r["progress"]}% complete</span><br>'
            f'<span class="meta">Flag: {r["flag"] or "None"} · Impact: {r["impact"]}</span>'
            f'</div>', unsafe_allow_html=True)
else:
    st.info("No projects match this filter.")

st.divider()
st.subheader("Update workstreams")
with st.expander("Add a workstream", expanded=False):
    with st.form("add_workstream", clear_on_submit=True):
        c1,c2 = st.columns(2)
        fn = c1.selectbox("Function", FUNCTIONS)
        project = c2.text_input("Project / initiative", placeholder="e.g. Store launch readiness")
        owner = c1.text_input("Owner", placeholder="Name")
        status = c2.selectbox("Status", STATUSES)
        progress = c1.slider("Progress",0,100,25)
        due = c2.date_input("Target date",date.today()+timedelta(days=14))
        update = st.text_area("Latest update",placeholder="What changed this week?")
        flag = st.text_input("Risk / dependency flag (optional)")
        impact = st.selectbox("Business impact",["High","Medium","Low"])
        next_steps = st.text_area("Recommended next steps", placeholder="List concrete actions, owners or decisions to unblock the work.")
        submitted = st.form_submit_button("Add workstream",type="primary")
        if submitted:
            if not project.strip():
                st.error("Project name is required. Nothing was added.")
            else:
                new = dict(id=f"NEW-{len(records)+1}",function=fn,project=project,owner=owner or "Unassigned",status=status,progress=progress,due=due,update=update or "No update supplied. Follow-up required.",flag=flag,impact=impact,next_steps=next_steps or "")
                st.session_state.records = safe_records(records+[new])
                st.success("Workstream added.")
                st.rerun()

with st.expander("Paste updates as JSON (optional)", expanded=False):
    st.caption("Accepts a JSON array of objects. Invalid rows are skipped; an empty or malformed payload will not break the app.")
    raw = st.text_area("JSON updates",height=130,placeholder='[{"function":"Marketing","project":"Campaign","owner":"A. Mehta","status":"At risk","progress":55}]')
    a,b = st.columns(2)
    if a.button("Import JSON"):
        try:
            parsed = json.loads(raw) if raw.strip() else []
            normalized = safe_records(parsed)
            if not normalized:
                st.warning("No valid records found. Existing data was left unchanged.")
            else:
                st.session_state.records = normalized
                st.success(f"Imported {len(normalized)} valid workstream(s); malformed rows were skipped.")
                st.rerun()
        except Exception:
            st.error("Could not parse that input. Please provide a JSON array. Existing data was left unchanged.")
    if b.button("Restore AI sample data"):
        st.session_state.records = safe_records(SAMPLE)
        st.rerun()

st.caption("Demo only · Illustrative Lenskart-style operating data, not actual company information. Changes persist for this browser session; connect a database for shared, durable team updates.")
