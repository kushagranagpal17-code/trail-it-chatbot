import re
from crawler import crawl_trail_it
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

FAISS_PATH = "trail_it_faiss"


# ============================================================
# 1. CRAWL TRAIL-IT WEBSITE
# ============================================================

print("=" * 70)
print("STARTING TRAIL-IT CRAWLER")
print("=" * 70)

docs = crawl_trail_it()

print(f"\n✓ Documents collected: {len(docs)}")

# ============================================================
# HELPER FOR CREATING CONTACT DOCUMENT
# ============================================================


def create_contact_document(docs):
    """
    Build a contact-focused document from the crawled homepage.
    Contact information is extracted dynamically, not hard-coded.
    """

    homepage_docs = [
        doc for doc in docs
        if doc.metadata.get("type") == "website"
        and "/trips/" not in doc.metadata.get("source", "")
    ]

    if not homepage_docs:
        print("Warning: No homepage document found.")
        return None

    # Preserve all extracted homepage text and URLs.
    homepage_content = "\n\n".join(
        doc.page_content.strip()
        for doc in homepage_docs
        if doc.page_content.strip()
    )

    if not homepage_content:
        print("Warning: Homepage content is empty.")
        return None

    return Document(
        page_content=(
            "TRAIL-IT HOMEPAGE — CONTACT AND SOCIAL INFORMATION\n"
            "The following content was extracted from the crawled "
            "Trail-it homepage. Use it to answer contact, email, "
            "phone, WhatsApp and social media questions.\n\n"
            + homepage_content
        ),
        metadata={
            "type": "contact",
            "source": homepage_docs[0].metadata.get("source", ""),
            "generated_from_homepage": True
        }
    )


# ============================================================
# 2. SPLIT DOCUMENTS INTO CHUNKS
# ============================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = []

for doc in docs:
    doc_chunks = splitter.split_documents([doc])
    chunks.extend(doc_chunks)

print(f"✓ Total chunks created: {len(chunks)}")


# ============================================================
# 3. CREATE EMBEDDINGS
# ============================================================

print("\nCreating embeddings...")

embeddings = OpenAIEmbeddings()


# ============================================================
# 4. CREATE FAISS DATABASE
# ============================================================

vector_store = FAISS.from_documents(
    chunks,
    embeddings
)

print("✓ FAISS database created")


# ============================================================
# 5. SAVE FAISS DATABASE
# ============================================================

vector_store.save_local(FAISS_PATH)

print(f"✓ FAISS database saved to: {FAISS_PATH}")


print("\n" + "=" * 70)
print("KNOWLEDGE BASE BUILD COMPLETE")
print("=" * 70)

