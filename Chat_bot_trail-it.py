import re
import os
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from urllib.parse import urljoin, urlparse
from playwright.sync_api import sync_playwright
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda


load_dotenv()

# Load Trail-it website

BASE_URL = "https://trail-it-hiking.fripo.in/"

MAX_TRIPS = 50

# ============================================================
# 2. EXTRACT TRIPS FROM HOMEPAGE
# ============================================================

def extract_trips_from_homepage(html):

    pattern = (
        r'\\"id\\":\\"([0-9a-fA-F-]{36})\\"'
        r',\\"title\\":\\"(.*?)\\"'
        r',\\"tripType\\":\\"(.*?)\\"'
        r',\\"startDate\\":\\"(.*?)\\"'
        r',\\"endDate\\":\\"(.*?)\\"'
        r',\\"tripLocation\\":\\"(.*?)\\"'
    )

    matches = re.findall(
        pattern,
        html
    )

    trips = []

    for match in matches:

        (
            trip_id,
            title,
            trip_type,
            start_date,
            end_date,
            location
        ) = match

        trip_url = (
            BASE_URL.rstrip("/")
            + "/trips/"
            + trip_id
        )

        trips.append({
            "trip_id": trip_id,
            "trip_title": title,
            "trip_type": trip_type,
            "start_date": start_date,
            "end_date": end_date,
            "location": location,
            "trip_url": trip_url
        })

    return trips


# ============================================================
# 3. CLEAN HTML
# ============================================================

def clean_html(html):

    soup = BeautifulSoup(
        html,
        "html.parser"
    )

    # Remove elements that don't contain useful
    # information for the chatbot.

    for element in soup([
        "script",
        "style",
        "noscript",
        "header",
        "footer",
        "nav",
        "form",
        "button",
        "svg"
    ]):

        element.decompose()

    text = soup.get_text(
        separator="\n",
        strip=True
    )

    return text


# ============================================================
# 4. CRAWL TRAIL-IT
# ============================================================

def crawl_trail_it():

    documents = []

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=True
        )

        page = browser.new_page(
            user_agent="Mozilla/5.0"
        )

        # ====================================================
        # HOMEPAGE
        # ====================================================

        print("\n" + "=" * 70)
        print("CRAWLING HOMEPAGE")
        print("=" * 70)

        page.goto(
            BASE_URL,
            wait_until="domcontentloaded",
            timeout=30000
        )

        page.wait_for_timeout(3000)

        homepage_html = page.content()

        # ----------------------------------------------------
        # Extract trips
        # ----------------------------------------------------

        trips = extract_trips_from_homepage(
            homepage_html
        )

        print(
            f"\nTrips discovered: {len(trips)}"
        )

        for trip in trips:

            print(
                f"  → {trip['trip_title']}"
            )

            print(
                f"    {trip['trip_url']}"
            )

        # ----------------------------------------------------
        # Create homepage document
        # ----------------------------------------------------

        homepage_text = clean_html(
            homepage_html
        )

        if homepage_text:

            homepage_document = Document(

                page_content=homepage_text,

                metadata={
                    "source": BASE_URL,
                    "type": "website"
                }

            )

            documents.append(
                homepage_document
            )

            print(
                "\n✓ Homepage document created"
            )

        # ====================================================
        # CRAWL INDIVIDUAL TRIPS
        # ====================================================

        print("\n" + "=" * 70)
        print("CRAWLING TRIP PAGES")
        print("=" * 70)

        trips = trips[:MAX_TRIPS]

        for index, trip in enumerate(trips, start=1):

            trip_url = trip["trip_url"]

            print(
                f"\n[{index}/{len(trips)}] "
                f"Crawling: {trip_url}"
            )

            try:

                page.goto(
                    trip_url,
                    wait_until="domcontentloaded",
                    timeout=30000
                )

                page.wait_for_timeout(2000)

                trip_html = page.content()

            except Exception as e:

                print(
                    f"  ✗ Could not load trip: {e}"
                )

                continue

            # ------------------------------------------------
            # Clean trip page
            # ------------------------------------------------

            trip_text = clean_html(
                trip_html
            )

            if not trip_text:

                print(
                    "  ✗ No text found"
                )

                continue

            # ------------------------------------------------
            # Create trip document
            # ------------------------------------------------

            document = Document(

                page_content=trip_text,

                metadata={
                    "source": trip_url,
                    "type": "trip",
                    "trip_id": trip["trip_id"],
                    "trip_url": trip_url,
                    "trip_title": trip["trip_title"],
                    "trip_type": trip["trip_type"],
                    "start_date": trip["start_date"],
                    "end_date": trip["end_date"],
                    "location": trip["location"]
                }

            )

            documents.append(
                document
            )

            print(
                f"  ✓ Trip document created"
            )

        browser.close()

    return documents


# ============================================================
# 5. RUN CRAWLER
# ============================================================

docs = crawl_trail_it()


print("\n" + "=" * 70)
print("CRAWLING COMPLETE")
print("=" * 70)

print(
    f"Total documents: {len(docs)}"
)


for doc in docs:

    print(
        doc.metadata
    )

# Split documents

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 800,
    chunk_overlap = 150,
)

chunks = []

for doc in docs:

    doc_chunks = splitter.split_documents(
        [doc]
    )

    chunks.extend(
        doc_chunks
    )


print("\n" + "=" * 70)
print("CHUNKING COMPLETE")
print("=" * 70)

print(
    f"Total chunks: {len(chunks)}"
)

# Build and save embeddings

FAISS_PATH = "trail_it_faiss"

embeddings = OpenAIEmbeddings()

print("\n" + "=" * 70)
print("BUILDING FAISS VECTOR DATABASE")
print("=" * 70)

vector_store = FAISS.from_documents(chunks,embeddings)

# Save FAISS database locally
vector_store.save_local(FAISS_PATH)

print(f"✓ FAISS database saved to: {FAISS_PATH}")

#Create retriever

retriever = vector_store.as_retriever(search_type = "similarity", search_kwargs= {"k":4})

# ============================================================
# DEBUG RETRIEVAL
# ============================================================

def debug_retrieval(question, k=4):

    debug_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k}
    )

    retrieved_docs = debug_retriever.invoke(question)

    print("\n" + "=" * 80)
    print("RETRIEVAL DEBUG MODE")
    print("=" * 80)

    print(f"\nQuestion: {question}")
    print(f"k = {k}")

    for i, doc in enumerate(retrieved_docs, start=1):

        print("\n" + "-" * 80)
        print(f"DOCUMENT {i}")
        print("-" * 80)

        print("Type:", doc.metadata.get("type"))
        print("Trip:", doc.metadata.get("trip_title"))
        print("Source:", doc.metadata.get("source"))

        print("\nCONTENT:")
        print(doc.page_content[:2000])

    print("\n" + "=" * 80)

#Format retrieved documents

def format_docs(retrieved_docs):
    formatted = []

    for doc in retrieved_docs:

        metadata = doc.metadata

        formatted.append(
            f"""
            Source: {metadata.get("source")}
            Type: {metadata.get("type")}
            Trip: {metadata.get("trip_title", "")}

            Content:
            {doc.page_content}
            """
        )

    return "\n\n".join(
        formatted
    )


parallel_chain = RunnableParallel({
    'question' : RunnablePassthrough(), 
    'context' : retriever | RunnableLambda(format_docs)
})

#Prompt

prompt = PromptTemplate(
    template = """
        You are the official Trail-it hiking assistant.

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

        Use ONLY the information provided in the context.

        Rules:

        1. Never invent information.
        2. If the context does not contain the answer, say:
        "I don't have that information right now. Please contact the Trail-it team for the latest details."
        3. When discussing a hike, clearly mention the hike name when useful.
        4. If multiple hikes match the question, distinguish between them.
        5. Keep responses concise and helpful.
        6. Do not expose internal metadata, embeddings, retrieval information,
        or technical implementation details.
        7. If the user asks about something unrelated to Trail-it,
        politely explain that you are the Trail-it hiking assistant.

        User question:
        {question}

        Context:
        {context}
        """, 
    input_variables = ['question', 'context']
)

#LLM

model = ChatOpenAI(model='gpt-5.6-luna')

#Output generation

parser = StrOutputParser()

main_chain = parallel_chain | prompt | model | parser

question = 'Are seats available for the Kaali Pahadi hike?'

answer = main_chain.invoke(question)

print("\n" + "=" * 70)
print("ANSWER")
print("=" * 70)

print(answer)





