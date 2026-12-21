import re
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from urllib.parse import urljoin, urlparse
from playwright.sync_api import sync_playwright
from langchain_core.documents import Document



# Load Trail-it website

BASE_URL = "https://trail-it-hiking.fripo.in/"
TRIPS_PREFIX = BASE_URL.rstrip("/") + "/trips/"
MAX_PAGES = 50

def get_trip_id(url):
    return url.rstrip("/").split("/")[-1]

def crawl_trail_it(base_url, max_pages=50):

    documents = []

    visited = set()
    pages_to_visit = [base_url]

    base_domain = urlparse(base_url).netloc
    trips_prefix = base_url.rstrip("/") + "/trips/"

    with sync_playwright() as p:

        browser = p.chromium.launch(
            headless=True
        )

        page = browser.new_page(
            user_agent="Mozilla/5.0"
        )

        while pages_to_visit and len(visited) < max_pages:

            url = pages_to_visit.pop(0)

            if url in visited:
                continue

            print(f"\nCrawling: {url}")

            try:

                page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=30000
                )

                page.wait_for_timeout(2000)

            except Exception as e:

                print(f"Could not load {url}: {e}")
                continue

            visited.add(url)

            # ==================================================
            # 1. GET RENDERED HTML
            # ==================================================

            html = page.content()


            if "/trips/" in html:
                print("FOUND /trips/ in HTML")

                soup = BeautifulSoup(html, "html.parser")

                trip_matches = [
                    tag.get("href")
                    for tag in soup.find_all(href=True)
                    if "/trips/" in tag.get("href")
                    ]

                print("Trip hrefs found:", trip_matches)

            else:
                print("NO /trips/ FOUND IN RENDERED HTML")

            trip_id = "528a2887-ca65-4e1c-8ee9-4142287c5789"

            if trip_id in html:
                print("Trip ID FOUND in homepage HTML")
            else:
                print("Trip ID NOT FOUND in homepage HTML")

            soup = BeautifulSoup(
                html,
                "html.parser"
            )

            page_title = ""

            if soup.title:
                page_title = soup.title.get_text(
                    strip=True
                )
            # ==================================================
            # 2. FIND LINKS BEFORE CLEANING HTML
            # ==================================================

            links = page.locator("a[href]").all()

            for link in links:

                try:

                    href = link.get_attribute("href")

                    if not href:
                        continue

                    next_url = urljoin(
                        url,
                        href
                    )

                    # Remove fragments
                    next_url = next_url.split("#")[0]

                    # Remove trailing slash
                    if next_url != base_url:
                        next_url = next_url.rstrip("/")

                    parsed_url = urlparse(next_url)

                    # ------------------------------------------
                    # Only Trail-it domain
                    # ------------------------------------------

                    if parsed_url.netloc != base_domain:
                        continue

                    # ------------------------------------------
                    # Homepage
                    # ------------------------------------------

                    is_homepage = (
                        next_url == base_url.rstrip("/")
                    )

                    # ------------------------------------------
                    # Trip page
                    # ------------------------------------------

                    is_trip = (
                        next_url.startswith(
                            trips_prefix.rstrip("/")
                        )
                    )

                    if is_homepage or is_trip:

                        if (
                            next_url not in visited
                            and next_url not in pages_to_visit
                        ):

                            pages_to_visit.append(
                                next_url
                            )

                            if is_trip:

                                print(
                                    f"  → Found trip: {next_url}"
                                )

                except Exception:
                    continue

            # ==================================================
            # 3. DETERMINE PAGE TYPE
            # ==================================================

            if url.startswith(trips_prefix):

                page_type = "trip"
                trip_id = get_trip_id(url)

            else:

                page_type = "website"
                trip_id = None

            # ==================================================
            # 4. CLEAN HTML
            # ==================================================

            clean_soup = BeautifulSoup(
                html,
                "html.parser"
            )

            for element in clean_soup([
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

            # ==================================================
            # 5. EXTRACT CLEAN TEXT
            # ==================================================

            text = clean_soup.get_text(
                separator="\n",
                strip=True
            )

            if not text:
                continue

            # ==================================================
            # 6. CREATE DOCUMENT
            # ==================================================

            if page_type == "trip":

                document = Document(

                    page_content=text,

                    metadata={
                        "source": url,
                        "type": "trip",
                        "trip_id": trip_id,
                        "trip_url": url
                    }

                )

                print(
                    f"  ✓ Trip document created: {trip_id}"
                )

            else:

                document = Document(

                    page_content=text,

                    metadata={
                        "source": url,
                        "type": "website"
                    }

                )

                print(
                    "  ✓ Website document created"
                )

            documents.append(document)

            links = page.locator("a[href]").all()

            print(
                f"Total links on page: {len(links)}"
                )

            for link in links:

                href = link.get_attribute("href")

                print(href)

        browser.close()

    return documents

docs = crawl_trail_it(
    BASE_URL,
    MAX_PAGES
)

print("\n" + "=" * 60)
print("CRAWLING COMPLETE")
print("=" * 60)

print(f"Total documents: {len(docs)}")

for doc in docs:

    print(
        doc.metadata
    )

with sync_playwright() as p:

    browser = p.chromium.launch(headless=False)

    page = browser.new_page(
        user_agent="Mozilla/5.0"
    )

    # -----------------------------------------
    # Capture network requests
    # -----------------------------------------

    def log_request(request):

        url = request.url

        if (
            "api" in url.lower()
            or "trip" in url.lower()
            or "event" in url.lower()
            or "experience" in url.lower()
        ):

            print("REQUEST:")
            print(request.method, url)
            print()

    page.on("request", log_request)

    # -----------------------------------------
    # Open website
    # -----------------------------------------

    page.goto(
        BASE_URL,
        wait_until="domcontentloaded",
        timeout=30000
    )

    page.wait_for_timeout(5000)

    print("Page loaded")

    browser.close()

