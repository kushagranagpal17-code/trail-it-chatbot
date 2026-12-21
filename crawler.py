import re
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from playwright.sync_api import sync_playwright
from langchain_core.documents import Document


#1. Load Trail-it website

BASE_URL = "https://trail-it-hiking.fripo.in/"

MAX_TRIPS = 50

# ============================================================
# 2. EXTRACT TRIPS AND CONTENT FROM HOMEPAGE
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

def extract_page_content(html: str, page_url: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements only.
    # Keep nav and footer because they may contain contact links.
    for element in soup.select(
        "script, style, noscript, svg"
    ):
        element.decompose()

    sections = []

    # Extract visible text.
    page_text = soup.get_text(separator="\n", strip=True)

    if page_text:
        sections.append("PAGE TEXT:\n" + page_text)

    # Extract every useful link and preserve its destination.
    links = []

    for a in soup.find_all("a", href=True):
        label = a.get_text(" ", strip=True) or "Link"
        href = a["href"].strip()

        if not href or href.startswith(("#", "javascript:")):
            continue

        full_url = urljoin(page_url, href)

        links.append(f"{label}: {full_url}")

    if links:
        sections.append(
            "PAGE LINKS:\n" + "\n".join(dict.fromkeys(links))
        )

    return "\n\n".join(sections)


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

        page_text = extract_page_content(homepage_html, BASE_URL)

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

        if page_text:
            homepage_document = Document(
                page_content=page_text,
                metadata={
                    "source": BASE_URL,
                    "type": "website"
                }
            )

            documents.append(homepage_document)

            print("\n✓ Homepage document created")

            # Debug: show contact and social links found by crawler.
            print("\n--- HOMEPAGE CONTACT / SOCIAL LINK CHECK ---")

            for line in page_text.splitlines():
                if re.search(
                    r"email|mailto:|tel:|phone|instagram|linkedin|"
                    r"facebook|whatsapp|contact|twitter",
                    line,
                    re.IGNORECASE
                ):
                    print(line)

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

            trip_text = extract_page_content(trip_html, trip_url)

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
