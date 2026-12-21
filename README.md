# Lenskart Leadership Execution Hub (sample)

A Streamlit project tracker for eight standard business functions. Includes:
- Leadership dashboard with top-three attention ranking
- Owners, status, progress, due dates, impact and risk/dependency flags
- Function/status filters and portfolio charts
- Add-workstream form and optional JSON import
- Defensive input normalization: malformed rows are skipped, invalid JSON is caught, and empty data renders safely

All sample initiatives and owners are fictional and illustrative, not Lenskart internal information.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy a shareable link with Streamlit Community Cloud
1. Create a GitHub repository (for example `lenskart-leadership-tracker`).
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Sign in at https://share.streamlit.io/ using GitHub and authorize repository access.
4. Choose **New app**, select the repository, branch (`main`), and main file path (`app.py`).
5. Click **Deploy**. Streamlit will provide a public `*.streamlit.app` URL you can share.
6. For durable multi-user updates, replace session-state storage with a shared database (e.g. Supabase/Postgres) and add authentication before using real company data.

## Notes
This demo stores edits in Streamlit session state, so it is suitable for evaluation, not production collaboration. The app is designed to tolerate empty input, invalid JSON, non-object rows, missing fields, unknown statuses and invalid progress values.
