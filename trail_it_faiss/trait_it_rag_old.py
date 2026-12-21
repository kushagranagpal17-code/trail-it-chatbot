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


# ============================================================
# 1. LOAD ENVIRONMENT VARIABLES
# ============================================================

load_dotenv()


# ============================================================
# 2. FAISS DATABASE LOCATION
# ============================================================

FAISS_PATH = "trail_it_faiss"
DEFAULT_K = 4


# ============================================================
# 3. LOAD EMBEDDING MODEL
# ============================================================

embeddings = OpenAIEmbeddings()


# ============================================================
# 4. LOAD EXISTING FAISS DATABASE
# ============================================================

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
# 5. GET ALL DOCUMENTS FROM FAISS
# ============================================================

all_documents = list(vector_store.docstore._dict.values())

print(f"✓ Documents available in FAISS: {len(all_documents)}")


# ============================================================
# 6. BUILD TRIP INDEX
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


print(f"✓ Unique trips indexed: {len(trip_index)}")


# ============================================================
# DATE HELPERS
# ============================================================

def get_trip_date(trip):
    """
    Convert the trip's start_date into a Python date.
    """

    start_date = trip.get("start_date")

    if not start_date:
        return None

    try:
        return datetime.fromisoformat(
            start_date.replace("Z", "+00:00")
        ).date()

    except Exception:
        return None


def get_target_date_from_question(question):
    """
    Detect relative dates such as:

    - today
    - tomorrow
    - Saturday
    - Sunday
    - this Saturday
    - this Sunday

    Returns a Python date or None.
    """

    question_lower = question.lower()

    # Use India timezone because Trail-it operates around Delhi NCR.
    today = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    # --------------------------------------------------------
    # TODAY
    # --------------------------------------------------------

    if re.search(r"\btoday\b", question_lower):
        return today

    # --------------------------------------------------------
    # TOMORROW
    # --------------------------------------------------------

    if re.search(r"\btomorrow\b", question_lower):
        return today + timedelta(days=1)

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
                target_weekday - today.weekday()
            ) % 7

            # If today itself is mentioned, keep today.
            if days_ahead == 0:
                return today

            return today + timedelta(
                days=days_ahead
            )

    return None


# ============================================================
# FIND TRIPS BY DATE
# ============================================================

def find_trips_by_date(target_date):

    matches = []

    for trip in trip_index.values():

        trip_date = get_trip_date(trip)

        if trip_date == target_date:
            matches.append(trip)

    return matches


# ============================================================
# 7. FIND TRIPS MENTIONED IN THE QUESTION
# ============================================================

def normalize_text(text):
    """
    Normalize text for reliable matching.

    Example:

        "KAALI PAHADI HIKE 🌿🥾"

    becomes:

        "kaali pahadi hike"
    """

    text = text.lower()

    # Replace punctuation/special characters with spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Collapse multiple spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# DYNAMIC DATE WORDS
# ============================================================

# These are generated dynamically from Python's calendar module.
# We don't hard-code Trail-it-specific words.
#
# Date words should NOT be treated as hike-name identifiers,
# because date handling is done separately.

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
    Convert a trip title into unique meaningful tokens.

    Date-related words such as Saturday, Sunday, January, etc.
    are excluded because dates are handled separately.

    No Trail-it trip names are hard-coded.
    No manually maintained ignored_words list is required.
    """

    normalized = normalize_text(title)

    tokens = normalized.split()

    # Remove:
    # - very short tokens
    # - dynamically recognised date words
    tokens = [
        token
        for token in tokens
        if len(token) >= 3
        and token not in DATE_WORDS
    ]

    # Remove duplicates
    return list(dict.fromkeys(tokens))


# ============================================================
# CORPUS-WIDE DOCUMENT FREQUENCY
# ============================================================

def build_global_document_frequency():
    """
    Build document frequency across ALL indexed documents.

    This helps distinguish:
    
        "Trail It"
        "hike"
        "trail"
        "lake"

    from genuinely distinctive trip terms.

    Terms appearing throughout the website receive lower
    weights automatically.

    No brand names or ignored words are hard-coded.
    """

    document_frequency = {}

    for doc in all_documents:

        text_parts = []

        page_content = doc.page_content or ""

        trip_title = doc.metadata.get(
            "trip_title",
            ""
        )

        text_parts.append(page_content)
        text_parts.append(trip_title)

        normalized = normalize_text(
            " ".join(text_parts)
        )

        tokens = set(
            token
            for token in normalized.split()
            if len(token) >= 3
            and token not in DATE_WORDS
        )

        for token in tokens:

            document_frequency[token] = (
                document_frequency.get(token, 0) + 1
            )

    return document_frequency


global_document_frequency = (
    build_global_document_frequency()
)


# ============================================================
# BUILD TRIP TITLE IDF INDEX
# ============================================================

def build_trip_idf_index():
    """
    Build an IDF-style index across all currently known trips.

    Rare title words receive higher weights.
    Common title words receive lower weights.

    The calculation is dynamic and automatically adapts
    when new hikes are added to the knowledge base.
    """

    total_trips = len(trip_index)

    if total_trips == 0:
        return {}

    # --------------------------------------------------------
    # Count how many DIFFERENT trips contain each token
    # --------------------------------------------------------

    document_frequency = {}

    for trip in trip_index.values():

        title = trip.get(
            "trip_title",
            ""
        )

        tokens = get_title_tokens(title)

        # Count each token only once per trip
        unique_tokens = set(tokens)

        for token in unique_tokens:

            document_frequency[token] = (
                document_frequency.get(token, 0) + 1
            )

    # --------------------------------------------------------
    # Calculate smoothed IDF
    # --------------------------------------------------------

    idf = {}

    for token, df in document_frequency.items():

        idf[token] = (
            math.log(
                (total_trips + 1) / (df + 1)
            )
            + 1
        )

    return idf


# Build dynamically when rag.py starts
trip_idf = build_trip_idf_index()


# ============================================================
# BUILD GLOBAL CORPUS IDF
# ============================================================

def get_global_idf(token):
    """
    Return a corpus-wide rarity score for a token.

    A token appearing in many indexed documents gets a low score.

    This is particularly useful for terms such as:
        trail
        hike
        Trail-it
        trek

    without having to hard-code them as ignored words.
    """

    total_documents = len(all_documents)

    if total_documents == 0:
        return 1.0

    df = global_document_frequency.get(
        token,
        0
    )

    return (
        math.log(
            (total_documents + 1) / (df + 1)
        )
        + 1
    )


# ============================================================
# TITLE PHRASES
# ============================================================

def get_title_phrases(title):
    """
    Generate two-word phrases from a title.

    Date words have already been removed by get_title_tokens().
    """

    tokens = get_title_tokens(title)

    phrases = []

    for i in range(len(tokens) - 1):

        phrase = (
            f"{tokens[i]} {tokens[i + 1]}"
        )

        phrases.append(phrase)

    return phrases


# ============================================================
# FIND TRIPS MENTIONED IN QUESTION
# ============================================================

def find_matching_trips(question):
    """
    Dynamically identify which Trail-it trip(s) the user
    is referring to.

    Uses:

    1. Trip-title IDF
    2. Global corpus IDF
    3. Exact phrase matching
    4. Multiple-token matching

    Date words are excluded because date matching is handled
    independently.

    No trip names are hard-coded.
    No manually maintained ignored_words list.

    Returns:

        []               -> no trip identified
        [trip]           -> one trip identified
        [trip, ...]      -> multiple possible trips
    """

    question_normalized = normalize_text(question)

    question_tokens = set(
        token
        for token in question_normalized.split()
        if len(token) >= 3
        and token not in DATE_WORDS
    )

    if not question_tokens:
        return []

    trip_scores = {}

    # --------------------------------------------------------
    # Score every trip
    # --------------------------------------------------------

    for trip in trip_index.values():

        trip_id = trip["trip_id"]
        title = trip["trip_title"]

        title_tokens = get_title_tokens(title)

        matched_tokens = [
            token
            for token in title_tokens
            if token in question_tokens
        ]

        if not matched_tokens:
            continue

        # ----------------------------------------------------
        # Calculate weighted token score
        # ----------------------------------------------------

        score = 0.0

        for token in matched_tokens:

            title_weight = trip_idf.get(
                token,
                1.0
            )

            corpus_weight = get_global_idf(
                token
            )

            # Combining both makes a token strong only when
            # it is relatively distinctive in trip titles AND
            # not widespread across the entire website corpus.
            score += (
                title_weight *
                corpus_weight
            )

        # ----------------------------------------------------
        # Phrase matching bonus
        # ----------------------------------------------------

        title_phrases = get_title_phrases(
            title
        )

        matched_phrases = [
            phrase
            for phrase in title_phrases
            if phrase in question_normalized
        ]

        if matched_phrases:

            # Exact phrase is a strong signal.
            score += (
                3.0 *
                len(matched_phrases)
            )

        # ----------------------------------------------------
        # Multi-token bonus
        # ----------------------------------------------------

        if len(matched_tokens) >= 2:
            score *= 1.25

        # ----------------------------------------------------
        # Store diagnostic information
        # ----------------------------------------------------

        trip_scores[trip_id] = {
            "score": score,
            "matched_tokens": matched_tokens,
            "matched_phrases": matched_phrases
        }

    # --------------------------------------------------------
    # No matching trip
    # --------------------------------------------------------

    if not trip_scores:
        return []

    # --------------------------------------------------------
    # Sort by score
    # --------------------------------------------------------

    ranked_trips = sorted(
        trip_scores.items(),
        key=lambda item: item[1]["score"],
        reverse=True
    )

    best_score = ranked_trips[0][1]["score"]

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Don't treat a weak incidental match as a trip reference.
    #
    # This threshold is deliberately conservative.
    # --------------------------------------------------------

    MIN_SCORE = 2.0
    SCORE_RATIO = 0.80

    if best_score < MIN_SCORE:
        return []

    strong_matches = [
        trip_id
        for trip_id, data in ranked_trips
        if (
            data["score"]
            >= best_score * SCORE_RATIO
        )
    ]

    # --------------------------------------------------------
    # Convert trip IDs back to trip objects
    # --------------------------------------------------------

    matches = [
        trip_index[trip_id]
        for trip_id in strong_matches
    ]

    return matches


# ============================================================
# 8. GET DOCUMENTS BELONGING TO A TRIP
# ============================================================

def get_trip_documents(trip_id):

    documents = []

    for doc in all_documents:

        if doc.metadata.get("trip_id") == trip_id:
            documents.append(doc)

    return documents


# ============================================================
# 9. RETRIEVE DOCUMENTS
# ============================================================

def retrieve_documents(question, k=DEFAULT_K):

    # ========================================================
    # FIRST: DATE-AWARE RESOLUTION
    #
    # If the user gives a date/day, date matching gets priority.
    # ========================================================

    target_date = get_target_date_from_question(
        question
    )

    # We still calculate title matches, but ONLY after
    # determining the date.
    question_trip_matches = []

    date_trip_matches = []

    if target_date:

        date_trip_matches = find_trips_by_date(
            target_date
        )

        # Try to find a specific trip reference too.
        question_trip_matches = find_matching_trips(
            question
        )

    else:

        # No date in question -> normal trip matching
        question_trip_matches = find_matching_trips(
            question
        )

    # ========================================================
    # DEBUG INFORMATION
    # ========================================================

    print("\n" + "=" * 80)
    print("TRIP-AWARE RETRIEVAL")
    print("=" * 80)

    print("Question:", question)

    if target_date:
        print(
            "Detected date:",
            target_date
        )

        print(
            "Hikes on date:",
            len(date_trip_matches)
        )

    else:
        print("Detected date: None")

    # ========================================================
    # CASE 1
    #
    # DATE EXISTS + MULTIPLE HIKES ON THAT DATE
    #
    # Do NOT automatically select one.
    # Only select one if the question contains a specific
    # trip reference that intersects with that date.
    # ========================================================

    if target_date and len(date_trip_matches) > 1:

        date_trip_ids = {
            trip["trip_id"]
            for trip in date_trip_matches
        }

        specific_matches = [
            trip
            for trip in question_trip_matches
            if trip["trip_id"] in date_trip_ids
        ]

        # ----------------------------------------------------
        # Exactly one specific hike on that date
        # ----------------------------------------------------

        if len(specific_matches) == 1:

            trip = specific_matches[0]

            print(
                "\nDate + specific trip identified:"
            )

            print(
                trip["trip_title"]
            )

            documents = get_trip_documents(
                trip["trip_id"]
            )

            print(
                f"Documents belonging to trip: "
                f"{len(documents)}"
            )

            return (
                documents[:k],
                trip
            )

        # ----------------------------------------------------
        # IMPORTANT:
        #
        # Multiple hikes on date and no unique trip match.
        #
        # Return ALL hikes on that date.
        # ask_trail_it() will ask the user to choose.
        # ----------------------------------------------------

        print(
            "\nMultiple hikes found on requested date."
        )

        for i, trip in enumerate(
            date_trip_matches,
            start=1
        ):

            print(
                f"{i}. "
                f"{trip['trip_title']} "
                f"({trip['start_date']})"
            )

        return (
            None,
            date_trip_matches
        )

    # ========================================================
    # CASE 2
    #
    # DATE EXISTS + EXACTLY ONE HIKE ON THAT DATE
    #
    # We can safely identify it.
    # ========================================================

    if target_date and len(date_trip_matches) == 1:

        trip = date_trip_matches[0]

        print(
            "\nExactly one hike found on requested date:"
        )

        print(
            trip["trip_title"]
        )

        documents = get_trip_documents(
            trip["trip_id"]
        )

        print(
            f"Documents belonging to trip: "
            f"{len(documents)}"
        )

        return (
            documents[:k],
            trip
        )

    # ========================================================
    # CASE 3
    #
    # DATE EXISTS + NO HIKE ON THAT DATE
    # ========================================================

    if target_date and len(date_trip_matches) == 0:

        print(
            "\nNo Trail-it hikes found on requested date."
        )

        return [], None

    # ========================================================
    # CASE 4
    #
    # NO DATE + EXACTLY ONE SPECIFIC TRIP
    # ========================================================

    if len(question_trip_matches) == 1:

        trip = question_trip_matches[0]

        print("\nMatched trip:")
        print(trip["trip_title"])

        documents = get_trip_documents(
            trip["trip_id"]
        )

        print(
            f"Documents belonging to trip: "
            f"{len(documents)}"
        )

        # ----------------------------------------------------
        # Since we already know the exact trip, retrieve
        # directly from its chunks.
        #
        # This is safer than retrieving globally and then
        # filtering the result.
        # ----------------------------------------------------

        return (
            documents[:k],
            trip
        )

    # ========================================================
    # CASE 5
    #
    # NO DATE + MULTIPLE SPECIFIC TRIPS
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
    # CASE 6
    #
    # NOTHING SPECIFIC IDENTIFIED
    #
    # Use normal FAISS retrieval for general questions such as:
    #
    # "What is Trail-it?"
    # "What is the cancellation policy?"
    # ========================================================

    print(
        "\nNo specific trip identified."
    )

    print(
        "Using normal FAISS retrieval."
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": k
        }
    )

    return (
        retriever.invoke(question),
        None
    )


# ============================================================
# 10. FORMAT RETRIEVED DOCUMENTS
# ============================================================

def format_docs(retrieved_docs):

    formatted_docs = []

    for doc in retrieved_docs:

        metadata = doc.metadata

        formatted_docs.append(
            f"""
                Source: {metadata.get("source")}
                Trip: {metadata.get("trip_title")}
                Date: {metadata.get("start_date")}
                Location: {metadata.get("location")}
                Content: {doc.page_content}
                """
            )

    return "\n\n".join(
        formatted_docs
    )


# ============================================================
# 11. PROMPT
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
    input_variables=[
        "question",
        "context"
    ]
)


# ============================================================
# 12. LLM
# ============================================================

model = ChatOpenAI(
    model="gpt-5.6-luna"
)


# ============================================================
# 13. OUTPUT PARSER
# ============================================================

parser = StrOutputParser()


# ============================================================
# 14. GENERATE ANSWER
# ============================================================

def ask_trail_it(question):

    retrieved_docs, trip_info = retrieve_documents(
        question
    )

    # ========================================================
    # MULTIPLE MATCHING TRIPS
    # ========================================================

    if isinstance(trip_info, list):

        if not trip_info:

            return (
                "I couldn't find any Trail-it hikes "
                "matching that request. "
                "Please contact the Trail-it team "
                "for details."
            )

        # ----------------------------------------------------
        # Check whether all trips have the same date.
        # This allows us to make the clarification more useful.
        # ----------------------------------------------------

        trip_dates = {
            get_trip_date(trip)
            for trip in trip_info
            if get_trip_date(trip)
        }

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
                f"I found {len(trip_info)} "
                f"Trail-it hikes on "
                f"{formatted_date}:\n\n"
            )

        else:

            response = (
                "I found multiple Trail-it "
                "hikes that could match "
                "your question:\n\n"
            )

        # ----------------------------------------------------
        # List the possible hikes
        # ----------------------------------------------------

        for i, trip in enumerate(
            trip_info,
            start=1
        ):

            trip_date = get_trip_date(
                trip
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
                f"{i}. **{trip['trip_title']}**\n"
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
    # NO DOCUMENTS FOUND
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
        retrieved_docs)

    final_prompt = prompt.format(
        question=question,
        context=context)

    answer = model.invoke(
        final_prompt)

    return parser.invoke(
        answer)


# ============================================================
# 15. RETRIEVAL DEBUGGING
# ============================================================

def debug_retrieval(question, k=4):

    retrieved_docs, trip_info = retrieve_documents(
        question,
        k=k
    )

    print("\n" + "=" * 80)
    print("RETRIEVAL DEBUG RESULT")
    print("=" * 80)

    # ========================================================
    # MULTIPLE TRIPS
    # ========================================================

    if isinstance(trip_info, list):

        print(
            "\nAMBIGUOUS QUESTION"
        )

        for i, trip in enumerate(
            trip_info,
            start=1
        ):

            trip_date = get_trip_date(
                trip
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
                    ))

            print(
                f"{i}. "
                f"{trip['trip_title']} "
                f"({formatted_date})")

            print(
                f"   Location: "
                f"{trip.get('location')}")

        return

    # ========================================================
    # NO DOCUMENTS
    # ========================================================

    if retrieved_docs is None:

        print(
            "No documents retrieved.")

        return

    # ========================================================
    # RETRIEVED DOCUMENTS
    # ========================================================

    print(
        f"\nDocuments retrieved: "
        f"{len(retrieved_docs)}"
    )

    for i, doc in enumerate(
        retrieved_docs,
        start=1):

        print("\n" + "-" * 80)

        print("-" * 80)

        metadata = doc.metadata

        print("Trip:",
            metadata.get("trip_title"))
        


# ============================================================
# 16. TEST THE RAG SYSTEM
# ============================================================

if __name__ == "__main__":

    test_questions = [

        "What is assembly location for this Saturday's hike?",
        "What should I carry for Sunday's hike?",
        "Is the Pali Lake hike suitable for beginners?",
        "What time should I reach for the Mangar Lake hike?",
        "Where do we meet for the Kaali Pahadi hike?",
        "What is Trail-it?",
        "What is the cancellation policy?",
        "Share the cost and links for upcoming hikes"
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