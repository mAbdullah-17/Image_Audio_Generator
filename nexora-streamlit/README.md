# NEXORA AI (Streamlit)

    python -m venv .venv
    .venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
    pip install -r requirements.txt
    copy .env.example .env        # macOS/Linux: cp .env.example .env
    streamlit run app.py

Fill in .env from your provider's documentation. It is set up for Free.ai (https://free.ai/api/); not yet tested live. Image sizes are requests, not guarantees.

No login: all visitors share the saved history. Keep the app local or private.
