import os
import re
import math
import calendar

from dotenv import load_dotenv
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage


# ============================================================
# 1. LOAD ENVIRONMENT
# ============================================================

load_dotenv()

FAISS_PATH = "trail_it_faiss"
DEFAULT_K = 4

TRAIL_IT_BASE_URL = "https://trail-it-hiking.fripo.in"


# ============================================================
# 2. LOAD FAISS
# ============================================================

embeddings = OpenAIEmbeddings()

if not os.path.exists(FAISS_PATH):
    raise FileNotFoundError(
        f"FAISS database not found at '{FAISS_PATH}'. "
        "Run build_knowledge_base.py first."
    )

vector_store = FAISS.load_local(
    FAISS_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print("✓ FAISS database loaded successfully")


# ============================================================
# 3. GET ALL DOCUMENTS
# ============================================================

all_documents = list(
    vector_store.docstore._dict.values()
)

print(
    f"✓ Documents available in FAISS: "
    f"{len(all_documents)}"
)


# ============================================================
# 4. BUILD TRIP INDEX
# ============================================================

trip_index = {}

for doc in all_documents:

    trip_id = doc.metadata.get("trip_id")
    trip_title = doc.metadata.get("trip_title")

    if not trip_id or not trip_title:
        continue

    if trip_id not in trip_index:

        trip_index[trip_id] = {
            "trip_id": trip_id,
            "trip_title": trip_title,
            "start_date": doc.metadata.get("start_date"),
            "end_date": doc.metadata.get("end_date"),
            "location": doc.metadata.get("location"),
            "source": doc.metadata.get("source")
        }


print(
    f"✓ Unique trips indexed: "
    f"{len(trip_index)}"
)


# ============================================================
# 5. DATE HELPERS
# ============================================================

def get_trip_date(trip):
    """
    Convert the trip start_date into a Python date.
    """

    start_date = trip.get("start_date")

    if not start_date:
        return None

    try:

        return datetime.fromisoformat(
            start_date.replace(
                "Z",
                "+00:00"
            )
        ).date()

    except Exception:

        return None


def get_target_date_from_question(question):
    """
    Detect relative dates such as:

    today
    tomorrow
    Saturday
    Sunday
    this Saturday
    this Sunday

    Returns a Python date or None.
    """

    question_lower = question.lower()

    # Trail-it operates in India, so use IST.
    today = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    # --------------------------------------------------------
    # TODAY
    # --------------------------------------------------------

    if re.search(
        r"\btoday\b",
        question_lower
    ):

        return today

    # --------------------------------------------------------
    # TOMORROW
    # --------------------------------------------------------

    if re.search(
        r"\btomorrow\b",
        question_lower
    ):

        return today + timedelta(
            days=1
        )

    # --------------------------------------------------------
    # DAYS OF WEEK
    # --------------------------------------------------------

    weekdays = {
        "monday": 0,
        "tuesday": 1,
        "wednesday": 2,
        "thursday": 3,
        "friday": 4,
        "saturday": 5,
        "sunday": 6
    }

    for day_name, target_weekday in weekdays.items():

        if re.search(
            rf"\b{day_name}\b",
            question_lower
        ):

            days_ahead = (
                target_weekday
                - today.weekday()
            ) % 7

            return today + timedelta(
                days=days_ahead
            )

    return None


def find_trips_by_date(target_date):
    """
    Return every trip whose start date matches target_date.
    """

    matches = []

    for trip in trip_index.values():

        trip_date = get_trip_date(
            trip
        )

        if trip_date == target_date:

            matches.append(trip)

    return matches


# ============================================================
# 6. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """
    Normalize text for reliable matching.
    """

    text = text.lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


# ============================================================
# 7. DYNAMIC DATE WORDS
# ============================================================

# We don't maintain a manual list of words such as
# Saturday, Sunday, January, etc.
#
# These are generated automatically from Python's calendar
# module.

DATE_WORDS = {
    day.lower()
    for day in calendar.day_name
}

DATE_WORDS.update(
    day.lower()
    for day in calendar.day_abbr
)

DATE_WORDS.update(
    month.lower()
    for month in calendar.month_name
    if month
)

DATE_WORDS.update(
    month.lower()
    for month in calendar.month_abbr
    if month
)


def get_title_tokens(title):
    """
    Convert a trip title into meaningful tokens.

    Date words are excluded because date matching is handled
    separately.

    No hike names are hard-coded.
    """

    normalized = normalize_text(
        title
    )

    tokens = normalized.split()

    tokens = [
        token
        for token in tokens
        if len(token) >= 3
        and token not in DATE_WORDS
    ]

    return list(
        dict.fromkeys(tokens)
    )


# ============================================================
# 8. DYNAMIC TRIP-TITLE IDF
# ============================================================

def build_trip_idf_index():
    """
    Calculate IDF across trip titles.

    Rare words get higher weights.
    Common words get lower weights.
    """

    total_trips = len(
        trip_index
    )

    if total_trips == 0:
        return {}

    document_frequency = {}

    for trip in trip_index.values():

        title = trip.get(
            "trip_title",
            ""
        )

        tokens = get_title_tokens(
            title
        )

        unique_tokens = set(
            tokens
        )

        for token in unique_tokens:

            document_frequency[token] = (
                document_frequency.get(
                    token,
                    0
                ) + 1
            )

    idf = {}

    for token, df in document_frequency.items():

        idf[token] = (
            math.log(
                (total_trips + 1)
                / (df + 1)
            )
            + 1
        )

    return idf


trip_idf = build_trip_idf_index()


# ============================================================
# 9. DYNAMIC TRIP-CONTENT FREQUENCY
# ============================================================

def build_trip_content_document_frequency():
    """
    Count how many different trips contain each word.

    This is important for distinguishing:

        Trail
        It
        Hike
        Trail-it

    from genuinely trip-specific terms such as:

        Pali
        Kaali
        Mangar

    No terms are hard-coded.
    """

    document_frequency = {}

    for trip_id in trip_index:

        trip_docs = [
            doc
            for doc in all_documents
            if doc.metadata.get(
                "trip_id"
            ) == trip_id
        ]

        trip_tokens = set()

        for doc in trip_docs:

            content = normalize_text(
                doc.page_content or ""
            )

            tokens = [
                token
                for token in content.split()
                if len(token) >= 3
                and token not in DATE_WORDS
            ]

            trip_tokens.update(
                tokens
            )

        for token in trip_tokens:

            document_frequency[token] = (
                document_frequency.get(
                    token,
                    0
                ) + 1
            )

    return document_frequency


trip_content_df = (
    build_trip_content_document_frequency()
)


def get_trip_content_idf(token):
    """
    Calculate how distinctive a term is across trips.
    """

    total_trips = len(
        trip_index
    )

    if total_trips == 0:
        return 1.0

    df = trip_content_df.get(
        token,
        0
    )

    return (
        math.log(
            (total_trips + 1)
            / (df + 1)
        )
        + 1
    )


# ============================================================
# 10. TITLE PHRASES
# ============================================================

def get_title_phrases(title):
    """
    Generate adjacent two-word phrases from a title.
    """

    tokens = get_title_tokens(
        title
    )

    phrases = []

    for i in range(
        len(tokens) - 1
    ):

        phrases.append(
            f"{tokens[i]} "
            f"{tokens[i + 1]}"
        )

    return phrases


# ============================================================
# 11. FIND SPECIFIC TRIPS
# ============================================================

def find_matching_trips(question):
    """
    Dynamically identify which trip the user is referring to.

    Uses:

    - Trip-title IDF
    - Trip-content IDF
    - Phrase matching
    - Multi-token matching

    Date words are excluded.

    No hike names are hard-coded.
    No manually maintained ignored_words list.
    """

    question_normalized = normalize_text(
        question
    )

    question_tokens = {
        token
        for token in question_normalized.split()
        if len(token) >= 3
        and token not in DATE_WORDS
    }

    if not question_tokens:

        return []

    trip_scores = {}

    # --------------------------------------------------------
    # Score every trip
    # --------------------------------------------------------

    for trip in trip_index.values():

        trip_id = trip["trip_id"]

        title = trip["trip_title"]

        title_tokens = get_title_tokens(
            title
        )

        matched_tokens = [
            token
            for token in title_tokens
            if token in question_tokens
        ]

        if not matched_tokens:

            continue

        score = 0.0

        meaningful_tokens = []

        # ----------------------------------------------------
        # Token scoring
        # ----------------------------------------------------

        for token in matched_tokens:

            title_idf = trip_idf.get(
                token,
                1.0
            )

            content_idf = get_trip_content_idf(
                token
            )

            weight = (
                title_idf
                * content_idf
            )

            score += weight

            # A term must have some degree of rarity across
            # trip content to be considered meaningful.
            if content_idf >= 1.20:

                meaningful_tokens.append(
                    token
                )

        # ----------------------------------------------------
        # Phrase matching
        # ----------------------------------------------------

        matched_phrases = [
            phrase
            for phrase in get_title_phrases(
                title
            )
            if phrase in question_normalized
        ]

        for phrase in matched_phrases:

            phrase_tokens = (
                phrase.split()
            )

            # Only give a strong phrase bonus if the phrase
            # contains at least one trip-specific term.
            if any(
                get_trip_content_idf(
                    token
                ) >= 1.20
                for token in phrase_tokens
            ):

                score += 3.0

        # ----------------------------------------------------
        # Multi-token bonus
        # ----------------------------------------------------

        if len(meaningful_tokens) >= 2:

            score *= 1.25

        # ----------------------------------------------------
        # If the only matched terms are common across trips,
        # this is NOT enough to identify a hike.
        # ----------------------------------------------------

        if not meaningful_tokens:

            continue

        trip_scores[trip_id] = {
            "score": score,
            "matched_tokens": matched_tokens,
            "meaningful_tokens": meaningful_tokens,
            "matched_phrases": matched_phrases
        }

    # --------------------------------------------------------
    # Nothing matched
    # --------------------------------------------------------

    if not trip_scores:

        return []

    # --------------------------------------------------------
    # Rank trips
    # --------------------------------------------------------

    ranked_trips = sorted(
        trip_scores.items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )

    best_score = (
        ranked_trips[0][1]["score"]
    )

    # Conservative threshold.
    MIN_SCORE = 2.0

    SCORE_RATIO = 0.80

    if best_score < MIN_SCORE:

        return []

    strong_matches = [
        trip_id
        for trip_id, data
        in ranked_trips
        if data["score"]
        >= best_score * SCORE_RATIO
    ]

    return [
        trip_index[trip_id]
        for trip_id in strong_matches
    ]


# ============================================================
# 12. GET TRIP DOCUMENTS
# ============================================================

def get_trip_documents(trip_id):

    documents = []

    for doc in all_documents:

        if doc.metadata.get(
            "trip_id"
        ) == trip_id:

            documents.append(
                doc
            )

    return documents


def get_all_trip_documents():

    return [
        doc
        for doc in all_documents
        if doc.metadata.get(
            "trip_id"
        )
    ]


# ============================================================
# 13. CANONICAL TRIP URL
# ============================================================

def get_trip_url(trip):
    """
    Construct the canonical trip URL directly from trip_id.

    This avoids relying on an incorrect/missing source field.
    """

    trip_id = trip.get(
        "trip_id"
    )

    if not trip_id:

        return trip.get(
            "source"
        )

    return (
        f"{TRAIL_IT_BASE_URL}"
        f"/trips/{trip_id}"
    )


# ============================================================
# 14. UPCOMING-HIKES REQUEST DETECTION
# ============================================================

def is_upcoming_hikes_request(question):
    """
    Detect requests for a list of upcoming hikes,
    particularly when cost/price/link information is requested.
    """

    q = normalize_text(
        question
    )

    upcoming_signal = bool(
        re.search(
            r"\b(upcoming|available|next|future)\b",
            q
        )
        or re.search(
            r"\b(all|list|what|which|show|share)\b"
            r".*\b(hikes|trips|experiences)\b",
            q
        )
    )

    information_signal = bool(
        re.search(
            r"\b(cost|costs|price|prices|fee|fees|"
            r"link|links|url|urls)\b",
            q
        )
    )

    return (
        upcoming_signal
        and information_signal
    )


# ============================================================
# 15. BUILD UPCOMING-HIKES CONTEXT
# ============================================================

def build_upcoming_hikes_context():
    """
    Build context containing ALL upcoming trips.

    This deliberately bypasses the normal FAISS k=4 retrieval.
    """

    today = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    upcoming_trips = []

    for trip in trip_index.values():

        trip_date = get_trip_date(
            trip
        )

        if (
            trip_date
            and trip_date >= today
        ):

            upcoming_trips.append(
                trip
            )

    # Sort chronologically.
    upcoming_trips.sort(
        key=lambda trip: (
            get_trip_date(
                trip
            )
            or datetime.max.date()
        )
    )

    sections = []

    for trip in upcoming_trips:

        documents = get_trip_documents(
            trip["trip_id"]
        )

        content = "\n\n".join(
            doc.page_content
            for doc in documents
        )

        sections.append(
            f"""
            Trip title:
            {trip["trip_title"]}

            Trip date:
            {trip.get("start_date")}

            Trip location:
            {trip.get("location")}

            Canonical trip URL:
            {get_trip_url(trip)}

            Trip content:
            {content}
            """
        )

    return "\n\n".join(
        sections
    )

# ============================================================
# CONVERSATION HISTORY
# ============================================================

def rewrite_followup_question(question, conversation_history):
    """
    Convert a conversational follow-up into a standalone question.

    Example:
        Previous:
        "Share the cost and links for upcoming hikes"

        User:
        "Tell me more about the 1st hike"

    Becomes:
        "Tell me more about Saturday Hike @ Pali Lake (Shorter route)"
    """

    if not conversation_history:
        return question

    # Only use the most recent messages to keep the prompt focused
    recent_history = conversation_history[-8:]

    history_text = ""

    for message in recent_history:
        role = message.get("role", "")
        content = message.get("content", "")

        if role == "user":
            history_text += f"USER: {content}\n"

        elif role == "assistant":
            history_text += f"ASSISTANT: {content}\n"

    rewrite_prompt = f"""
                    You are a question-rewriting assistant for Trail-it, a hiking
                    and outdoor experiences company.

                    Your job is to determine whether the user's latest question
                    depends on the previous conversation.

                    If it is a follow-up question, rewrite it as a complete,
                    standalone question that preserves the user's intent.

                    IMPORTANT RULES:

                    1. Resolve references such as:
                    - "the first hike"
                    - "the 2nd one"
                    - "that hike"
                    - "this hike"
                    - "the one on Sunday"
                    - "there"
                    - "that location"
                    - "what about this one"

                    2. If the previous assistant listed hikes in numbered order,
                    preserve that exact numbering.

                    3. Do NOT invent information.

                    4. Do NOT answer the question.

                    5. If the question is already standalone, return it unchanged.

                    6. Return ONLY the rewritten question.
                    Do not add explanations.

                    CONVERSATION:
                    {history_text}

                    LATEST USER QUESTION:
                    {question}
                    """

    try:
        llm = ChatOpenAI(
            model="gpt-5.6-luna")

        response = llm.invoke(
            [HumanMessage(content=rewrite_prompt)]
        )

        rewritten = response.content.strip()

        return rewritten

    except Exception:
        # If rewriting fails, continue with the original question
        return question

def is_contact_question(question):
    return bool(re.search(
        r"\b(contact|contact details|phone|telephone|mobile|"
        r"email|e-mail|instagram|facebook|linkedin|"
        r"social media|whatsapp|reach the team|get in touch)\b",
        question,
        re.IGNORECASE
    )
)

# ============================================================
# 16. RETRIEVE DOCUMENTS
# ============================================================

def retrieve_documents(
    question,
    k=DEFAULT_K
):

    # ========================================================
    # SPECIAL CASE: CONTACT DETAILS
    # ========================================================


    if is_contact_question(question):

        contact_docs = [
            doc
            for doc in all_documents
            if doc.metadata.get("type") == "contact"
            and doc.metadata.get("generated_from_homepage") is True
        ]

        print("\nContact question detected.")
        print(f"Contact documents retrieved: {len(contact_docs)}")

        if contact_docs:
            return contact_docs, None

        print(
            "No dedicated contact document found. "
            "Falling back to normal retrieval."
        )



    # ========================================================
    # SPECIAL CASE: UPCOMING HIKES LIST
    # ========================================================

    if is_upcoming_hikes_request(
        question
    ):

        print(
            "\nUpcoming-hikes list request detected."
        )

        context = (
            build_upcoming_hikes_context()
        )

        return (
            context,
            "UPCOMING_HIKES"
        )

    # ========================================================
    # DATE-AWARE RESOLUTION
    # ========================================================

    target_date = (
        get_target_date_from_question(
            question
        )
    )

    question_trip_matches = []

    date_trip_matches = []

    if target_date:

        date_trip_matches = (
            find_trips_by_date(
                target_date
            )
        )

        question_trip_matches = (
            find_matching_trips(
                question
            )
        )

    else:

        question_trip_matches = (
            find_matching_trips(
                question
            )
        )

    # ========================================================
    # DEBUG
    # ========================================================

    print("\n" + "=" * 80)

    print("TRIP-AWARE RETRIEVAL")

    print("=" * 80)

    print("Question:",question)

    if target_date:

        print("Detected date:",target_date)

        print("Hikes on date:",len(date_trip_matches))

    else:

        print("Detected date: None")

    # ========================================================
    # CASE 1:
    #
    # MULTIPLE HIKES ON DATE
    # ========================================================

    if (target_date and len(date_trip_matches) > 1):

        date_trip_ids = {
            trip["trip_id"]
            for trip in date_trip_matches
        }

        specific_matches = [
            trip
            for trip
            in question_trip_matches
            if trip["trip_id"]
            in date_trip_ids
        ]

        # If the user explicitly named one of those hikes,
        # select it.
        if len(specific_matches) == 1:

            trip = (
                specific_matches[0])

            print("\nDate + specific trip identified:")

            print(trip["trip_title"])

            documents = (
                get_trip_documents(
                    trip["trip_id"]))

            return (
                documents[:k],
                trip)

        # Otherwise DON'T GUESS.
        print(
            "\nMultiple hikes found "
            "on requested date.")

        for i, trip in enumerate(
            date_trip_matches,
            start=1):

            print(
                f"{i}. "
                f"{trip['trip_title']} "
                f"({trip['start_date']})"
            )

        return (
            None,
            date_trip_matches)

    # ========================================================
    # CASE 2:
    #
    # EXACTLY ONE HIKE ON DATE
    # ========================================================

    if (target_date
        and len(date_trip_matches) == 1):

        trip = (
            date_trip_matches[0])

        print(
            "\nExactly one hike found "
            "on requested date:")

        print(
            trip["trip_title"])

        documents = (
            get_trip_documents(
                trip["trip_id"]))

        return (
            documents[:k],
            trip)

    # ========================================================
    # CASE 3:
    #
    # DATE SPECIFIED BUT NO HIKE
    # ========================================================

    if (
        target_date
        and len(date_trip_matches) == 0):

        print(
            "\nNo Trail-it hikes found "
            "on requested date.")

        return (
            [],
            None)

    # ========================================================
    # CASE 4:
    #
    # ONE SPECIFIC TRIP
    # ========================================================

    if len(question_trip_matches) == 1:

        trip = (
            question_trip_matches[0])

        print(
            "\nMatched trip:")

        print(
            trip["trip_title"])

        documents = (
            get_trip_documents(
                trip["trip_id"]))

        print(
            f"Documents belonging to trip: "
            f"{len(documents)}")

        return (
            documents[:k],
            trip)

    # ========================================================
    # CASE 5:
    #
    # MULTIPLE SPECIFIC TRIPS
    # ========================================================

    if len(question_trip_matches) > 1:

        print(
            "\nMultiple possible trips found:"
        )

        for i, trip in enumerate(
            question_trip_matches,
            start=1
        ):

            print(
                f"{i}. "
                f"{trip['trip_title']} "
                f"({trip['start_date']})"
            )

        return (
            None,
            question_trip_matches
        )

    # ========================================================
    # CASE 6:
    #
    # GENERIC QUESTION
    #
    # Use normal FAISS retrieval.
    # ========================================================

    print(
        "\nNo specific trip identified."
    )

    print(
        "Using normal FAISS retrieval."
    )

    retriever = (
        vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": k
            }))

    return (
        retriever.invoke(
            question
        ),
        None)


# ============================================================
# 17. FORMAT DOCUMENTS
# ============================================================

def format_docs(
    retrieved_docs
):

    formatted_docs = []

    for doc in retrieved_docs:

        metadata = doc.metadata

        formatted_docs.append(
            f"""
            Source:
            {metadata.get("source")}

            Trip:
            {metadata.get("trip_title")}

            Date:
            {metadata.get("start_date")}

            Location:
            {metadata.get("location")}

            Content:
            {doc.page_content}
            """
        )

    return "\n\n".join(
        formatted_docs
    )


# ============================================================
# 18. STANDARD PROMPT
# ============================================================

prompt = PromptTemplate(
    template="""
            You are the official AI assistant for Trail-it, a hiking and outdoor activities company.

            Your job is to help users with questions about:

            - Trail-it hikes
            - upcoming trips
            - locations
            - dates and timings
            - prices
            - hike details
            - what to carry
            - cancellation/refund policies
            - Trail-it events and experiences

            Answer the user's question using ONLY the information provided in the context.

            Important Rules:

            1. Do not make up information and do not hallucinate.

            2. If the context does not contain the answer, say: "I don't have that information right now. Please contact the Trail-it team for details."

            3. If the question is about a specific hike, answer using information from that hike only.

            4. If multiple hikes match the question, clearly distinguish between them.

            5. Do not confuse different hikes just because they have similar locations, dates, or names.

            6. Keep responses concise, clear and helpful.

            7. Do not expose internal metadata, embeddings, retrieval information or database details.

            8. If the user asks about something unrelated to Trail-it, politely explain that you are the Trail-it hiking assistant.

            User question:

            {question}

            Context:

            {context}
            """,

    input_variables=["question","context"]
)


# ============================================================
# 19. UPCOMING HIKES PROMPT
# ============================================================

upcoming_prompt = PromptTemplate(
    template="""
            You are the official Trail-it hiking assistant.

            The user is asking for information about upcoming Trail-it hikes.

            Use ONLY the supplied context.

            The context contains ALL currently indexed upcoming hikes.

            For EVERY upcoming hike in the context:

            1. Give the hike name.

            2. Give the date.

            3. Give the price/cost if a price is explicitly present in that hike's content.

            4. Give the canonical trip URL supplied for that hike.

            5. Do NOT omit a hike just because its price is unavailable.

            6. If a price cannot be found, say: "Price not available in the current information."

            7. Do NOT invent prices.

            8. Use the COMPLETE URL exactly as supplied after "Canonical trip URL:".

            9. Do NOT substitute the homepage for a trip URL.

            10. Give one entry for EVERY upcoming hike.

            11. Keep the response concise and organized.

            User question:

            {question}

            Context:

            {context}
            """,

    input_variables=["question","context"]
)


# ============================================================
# 20. LLM
# ============================================================

model = ChatOpenAI(model="gpt-5.6-luna")

# ============================================================
# 21. OUTPUT PARSER
# ============================================================

parser = StrOutputParser()

# ============================================================
# 22. GENERATE ANSWER
# ============================================================

def ask_trail_it(question,conversation_history=None):

    # Resolve conversational references
    if conversation_history:
        question = rewrite_followup_question(
            question,
            conversation_history
        )

    retrieved_docs, trip_info = (
        retrieve_documents(question))

    # ========================================================
    # UPCOMING HIKES
    # ========================================================

    if trip_info == "UPCOMING_HIKES":

        final_prompt = (
            upcoming_prompt.format(
                question=question,
                context=retrieved_docs
            )
        )

        answer = model.invoke(final_prompt)

        return parser.invoke(answer)

    # ========================================================
    # MULTIPLE MATCHING TRIPS
    # ========================================================

    if isinstance(
        trip_info,
        list
    ):

        if not trip_info:

            return (
                "I couldn't find any Trail-it "
                "hikes matching that request. "
                "Please contact the Trail-it "
                "team for details."
            )

        trip_dates = {
            get_trip_date(trip)
            for trip in trip_info
            if get_trip_date(trip)
        }

        # ----------------------------------------------------
        # Same-date ambiguity
        # ----------------------------------------------------

        if len(trip_dates) == 1:

            trip_date = next(
                iter(trip_dates)
            )

            formatted_date = (
                trip_date.strftime(
                    "%A, %d %B %Y"
                )
            )

            response = (
                f"I found "
                f"{len(trip_info)} "
                f"Trail-it hikes on "
                f"{formatted_date}:\n\n"
            )

        else:

            response = (
                "I found multiple "
                "Trail-it hikes that "
                "could match your "
                "question:\n\n"
            )

        # ----------------------------------------------------
        # List hikes
        # ----------------------------------------------------

        for i, trip in enumerate(
            trip_info,
            start=1
        ):

            trip_date = (
                get_trip_date(
                    trip
                )
            )

            if trip_date:

                formatted_date = (
                    trip_date.strftime(
                        "%A, %d %B %Y"
                    )
                )

            else:

                formatted_date = (
                    "Date not available"
                )

            response += (
                f"{i}. "
                f"**{trip['trip_title']}**\n"
                f"   📅 {formatted_date}\n"
                f"   📍 "
                f"{trip.get('location', 'Location not available')}"
                f"\n\n"
            )

        response += (
            "Which hike would you like "
            "to know about?"
        )

        return response

    # ========================================================
    # NO DOCUMENTS
    # ========================================================

    if not retrieved_docs:

        return (
            "I couldn't find relevant information "
            "about that in the Trail-it knowledge base. "
            "Please contact the Trail-it team for details."
        )

    # ========================================================
    # NORMAL RAG
    # ========================================================

    context = format_docs(
        retrieved_docs
    )

    final_prompt = prompt.format(
        question=question,
        context=context
    )

    answer = model.invoke(
        final_prompt
    )

    return parser.invoke(
        answer
    )


# ============================================================
# 23. RETRIEVAL DEBUGGING
# ============================================================

def debug_retrieval(
    question,
    k=4
):

    retrieved_docs, trip_info = (
        retrieve_documents(
            question,
            k=k
        )
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "RETRIEVAL DEBUG RESULT"
    )

    print(
        "=" * 80
    )

    # ========================================================
    # UPCOMING HIKES
    # ========================================================

    if trip_info == "UPCOMING_HIKES":

        print(
            "\nUPCOMING HIKES REQUEST"
        )

        print(
            f"Context contains "
            f"{len(trip_index)} "
            f"indexed trips."
        )

        return

    # ========================================================
    # MULTIPLE TRIPS
    # ========================================================

    if isinstance(
        trip_info,
        list
    ):

        print(
            "\nAMBIGUOUS QUESTION"
        )

        for i, trip in enumerate(
            trip_info,
            start=1
        ):

            trip_date = (
                get_trip_date(
                    trip
                )
            )

            if trip_date:

                formatted_date = (
                    trip_date.strftime(
                        "%A, %d %B %Y"
                    )
                )

            else:

                formatted_date = (
                    trip.get(
                        "start_date",
                        "Date unavailable"
                    )
                )

            print(
                f"{i}. "
                f"{trip['trip_title']} "
                f"({formatted_date})"
            )

            print(
                f"   Location: "
                f"{trip.get('location')}"
            )

        return

    # ========================================================
    # NO DOCUMENTS
    # ========================================================

    if retrieved_docs is None:

        print(
            "No documents retrieved."
        )

        return

    # ========================================================
    # RETRIEVED DOCUMENTS
    # ========================================================

    # Handle a string defensively instead of treating each
    # character as a Document.
    if isinstance(retrieved_docs, str):
        print("\nRetrieved context is a string:")
        print(retrieved_docs)
        return

    print(
        f"\nDocuments retrieved: "
        f"{len(retrieved_docs)}"
    )

    for i, doc in enumerate(retrieved_docs, start=1):
        print("\n" + "-" * 80)
        print(f"Document {i}")
        print("-" * 80)

        print("Metadata:", doc.metadata)
        print("\nPage content:")
        print(doc.page_content)


# ============================================================
# 24. TEST THE RAG SYSTEM
# ============================================================

if __name__ == "__main__":

    test_questions = [
    
            "How do I contact the Trail-it team?",
            "What is the social media handles for Trail-it?",
            "Is there any email id?",
            "Are they on LinkedIn?",
            "What about their insta page?"    
    ]
    
    for question in test_questions:
    
        debug_retrieval(
            question,
            k=4)
    
        answer = ask_trail_it(
                question)
    
        print("\n" + "=" * 70)
    
        print("TRAIL-IT AI")
    
        print("=" * 70)
    
        print("\nQuestion:")
    
        print(question)
    
        print("\nAnswer:")
    
        print(answer)

        