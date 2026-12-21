import os
import streamlit as st
from pathlib import Path

try:
    os.environ["OPENAI_API_KEY"] = st.secrets["OPENAI_API_KEY"]
except (KeyError, FileNotFoundError):
    # Allows local development to use an existing environment variable or .env setup.
    pass

from trail_it_rag import ask_trail_it


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="Trail-it AI",
    page_icon="Trail_it_Logo_square.jpg",
    layout="centered",
    initial_sidebar_state="collapsed"
)


# ============================================================
# BRANDING
# ============================================================

LOGO_PATH = Path(__file__).parent / "Trail_it_Logo_square.jpg"

TRAIL_GREEN = "#174A32"
TRAIL_GREEN_DARK = "#103A27"
TRAIL_ORANGE = "#F7941D"
TRAIL_BG = "#F3F6F1"
CHAT_BG = "#FFFFFF"
TEXT_DARK = "#1F2933"
TEXT_LIGHT = "#667085"


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    f"""
    <style>

    /* -------------------------------------------------------
       GLOBAL PAGE
    ------------------------------------------------------- */

    .stApp {{
        background-color: {TRAIL_BG};
        color: {TEXT_DARK};
    }}

    /* Remove Streamlit top header */
    header {{
        visibility: hidden;
    }}

    /* Main content */
    .block-container {{
        max-width: 900px;
        padding-top: 2rem;
        padding-bottom: 6rem;
    }}


    /* -------------------------------------------------------
       TRAIL-IT HEADER
    ------------------------------------------------------- */

    .trail-header {{
        text-align: center;
        padding: 10px 0 25px 0;
    }}

    .trail-logo {{
        width: 90px;
        height: 90px;
        object-fit: contain;
        margin-bottom: 8px;
    }}

    .trail-title {{
        font-size: 36px;
        font-weight: 800;
        color: {TRAIL_GREEN};
        margin: 0;
        letter-spacing: -1px;
    }}

    .trail-title span {{
        color: {TRAIL_ORANGE};
    }}

    .trail-subtitle {{
        color: {TEXT_LIGHT};
        font-size: 16px;
        margin-top: 5px;
    }}

    .trail-line {{
        width: 55px;
        height: 4px;
        background-color: {TRAIL_ORANGE};
        border-radius: 10px;
        margin: 12px auto 0 auto;
    }}


    /* -------------------------------------------------------
       WELCOME CARD
    ------------------------------------------------------- */

    .welcome-card {{
        background: {CHAT_BG};
        border-radius: 18px;
        padding: 24px 28px;
        margin: 10px 0 25px 0;
        box-shadow: 0 3px 15px rgba(23, 74, 50, 0.08);
        border: 1px solid #E5EAE4;
    }}

    .welcome-title {{
        font-size: 19px;
        font-weight: 700;
        color: {TRAIL_GREEN};
        margin-bottom: 10px;
    }}

    .welcome-text {{
        font-size: 15px;
        line-height: 1.7;
        color: {TEXT_DARK};
    }}


    /* -------------------------------------------------------
       CHAT MESSAGES
    ------------------------------------------------------- */

    [data-testid="stChatMessage"] {{
        background-color: transparent;
        padding: 8px 0;
    }}

    [data-testid="stChatMessageContent"] {{
        border-radius: 15px;
    }}


    /* -------------------------------------------------------
       USER MESSAGE
    ------------------------------------------------------- */

    [data-testid="stChatMessage"]:has(
        [data-testid="stChatMessageAvatarUser"]
    ) [data-testid="stChatMessageContent"] {{
        background-color: {TRAIL_GREEN};
        color: white;
        padding: 12px 17px;
    }}


    /* -------------------------------------------------------
       ASSISTANT MESSAGE
    ------------------------------------------------------- */

    [data-testid="stChatMessage"]:has(
        [data-testid="stChatMessageAvatarAssistant"]
    ) [data-testid="stChatMessageContent"] {{
        background-color: white;
        color: {TEXT_DARK};
        padding: 15px 18px;
        border: 1px solid #E5EAE4;
        box-shadow: 0 2px 10px rgba(23, 74, 50, 0.05);
    }}


    /* -------------------------------------------------------
       CHAT INPUT
    ------------------------------------------------------- */

    [data-testid="stChatInput"] {{
        border-radius: 18px;
    }}

    [data-testid="stChatInput"] textarea {{
        background-color: white;
        border-radius: 16px;
        border: 1px solid #D9E1DA;
    }}

    [data-testid="stChatInput"] textarea:focus {{
        border-color: {TRAIL_GREEN};
        box-shadow: 0 0 0 1px {TRAIL_GREEN};
    }}


    /* -------------------------------------------------------
       SUGGESTION BUTTONS
    ------------------------------------------------------- */

    .suggestion-title {{
        font-size: 15px;
        font-weight: 700;
        color: {TRAIL_GREEN};
        margin-bottom: 8px;
    }}

    div.stButton > button {{
        border-radius: 12px;
        border: 1px solid #DCE5DD;
        background-color: white;
        color: {TEXT_DARK};
        min-height: 48px;
        font-size: 14px;
        transition: all 0.2s ease;
    }}

    div.stButton > button:hover {{
        border-color: {TRAIL_GREEN};
        color: {TRAIL_GREEN};
        background-color: #F7FAF7;
    }}


    /* -------------------------------------------------------
       SIDEBAR
    ------------------------------------------------------- */

    [data-testid="stSidebar"] {{
        background-color: white;
    }}

    [data-testid="stSidebar"] h2 {{
        color: {TRAIL_GREEN};
    }}


    /* -------------------------------------------------------
       LINKS
    ------------------------------------------------------- */

    a {{
        color: {TRAIL_GREEN};
    }}

    a:hover {{
        color: {TRAIL_ORANGE};
    }}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# HEADER
# ============================================================

if LOGO_PATH.exists():
    st.markdown('<div class="trail-header">', unsafe_allow_html=True)

    st.image(
        str(LOGO_PATH),
        width=90
    )

    st.markdown(
        f"""
        <div class="trail-title">
            Trail-it <span>AI</span>
        </div>

        <div class="trail-subtitle">
            Your Trail-it hiking assistant
        </div>

        <div class="trail-line"></div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("</div>", unsafe_allow_html=True)

else:
    st.markdown(
        f"""
        <div class="trail-header">
            <div class="trail-title">
                Trail-it <span>AI</span>
            </div>

            <div class="trail-subtitle">
                Your Trail-it hiking assistant
            </div>

            <div class="trail-line"></div>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# SESSION STATE
# ============================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# WELCOME MESSAGE
# ============================================================

if len(st.session_state.messages) == 0:

    st.markdown(
        f"""
        <div class="welcome-card">
            <div class="welcome-title">
                👋 Hi! I'm the Trail-it AI assistant.
            </div>
            <div class="welcome-text">
                I can help you with hikes, upcoming trips,
                locations, timings, prices, what to carry,
                difficulty levels and cancellation policies.
                <br><br>
                <b>What would you like to know?</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True    
    )


# ============================================================
# SUGGESTED QUESTIONS
# ============================================================

if len(st.session_state.messages) == 0:

    st.markdown(
        '<div class="suggestion-title">Try asking...</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "📅 What hikes are happening this weekend?",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                "What hikes are happening this weekend?"
            )
            st.rerun()

        if st.button(
            "🎒 What should I carry for the hikes?",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                "What should I carry for the hike?"
            )
            st.rerun()

        if st.button(
            "ℹ️ What is the cancellation policy?",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                "What is the cancellation policy?"
            )
            st.rerun()

    with col2:

        if st.button(
            "💰 Share the cost and links for upcoming hikes",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                "Share the cost and links for upcoming hikes"
            )
            st.rerun()

        if st.button(
            "📍 What is the assembly location for this Saturday's hike?",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                "What is the assembly location for this Saturday's hike?"
            )
            st.rerun()

        if st.button(
            "🥾 Is the upcoming hike suitable for beginners?",
            use_container_width=True
        ):
            st.session_state.pending_question = (
                "Is the upcoming hike suitable for beginners?"
            )
            st.rerun()


# ============================================================
# DISPLAY CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"],
        avatar=(
            str(LOGO_PATH)
            if message["role"] == "assistant" and LOGO_PATH.exists()
            else None
        )
    ):
        st.markdown(message["content"])


# ============================================================
# PROCESS PENDING QUESTION FROM BUTTON
# ============================================================

if "pending_question" in st.session_state:

    question = st.session_state.pending_question

    del st.session_state.pending_question

    # Add user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message(
        "assistant",
        avatar=str(LOGO_PATH) if LOGO_PATH.exists() else None
    ):

        with st.spinner("Checking the Trail-it trails... 🥾"):

            try:
                answer = ask_trail_it(question,st.session_state.messages)

            except Exception:
                answer = (
                    "Sorry, I ran into a problem while checking "
                    "the Trail-it information. Please try again."
                )

        st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )

    st.rerun()


# ============================================================
# CHAT INPUT
# ============================================================

user_question = st.chat_input(
    "Ask about Trail-it hikes..."
)


if user_question:
     # Keep history BEFORE adding the new question
    conversation_history = st.session_state.messages.copy()

    # Add user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    with st.chat_message("user"):
        st.markdown(user_question)

    # Generate response
    with st.chat_message(
        "assistant",
        avatar=str(LOGO_PATH) if LOGO_PATH.exists() else None
    ):

        with st.spinner("Checking the Trail-it trails... 🥾"):

            try:
                answer = ask_trail_it(user_question,conversation_history)

            except Exception as e:
                answer = (
                    "Sorry, I ran into a problem while checking "
                    "the Trail-it information. Please try again."
                )

        st.markdown(answer)

    # Save response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    if LOGO_PATH.exists():

        st.image(
            str(LOGO_PATH),
            width=100
        )

    st.markdown(
        f"""
        <h2 style="color:{TRAIL_GREEN};">
            Trail-it
        </h2>

        <p>
            <b>Live. Hike. Repeat.</b>
        </p>

        <p style="color:#667085;">
            Your AI-powered assistant for Trail-it
            hikes and outdoor experiences.
        </p>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### 🥾 Explore")

    st.markdown(
        """
        - 🏔️ Hikes & Trips
        - 📅 Upcoming Hikes
        - 📍 Locations
        - 💰 Prices
        - 🎒 What to Carry
        - 📋 Policies & FAQs
        """
    )

    st.divider()

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True
    ):
        st.session_state.messages = []
        st.rerun()

    st.markdown(
        f"""
        <div style="
            margin-top:30px;
            padding:15px;
            background:#F3F6F1;
            border-radius:12px;
            font-size:13px;
            color:#667085;
        ">
        🌿 Explore nature.<br>
        🤝 Meet new people.<br>
        🥾 Create stories.
        </div>
        """,
        unsafe_allow_html=True
    )