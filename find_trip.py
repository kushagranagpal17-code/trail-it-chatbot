import re
from playwright.sync_api import sync_playwright

BASE_URL = "https://trail-it-hiking.fripo.in/"

with sync_playwright() as p:

    browser = p.chromium.launch(
        headless=False
    )

    page = browser.new_page(
        user_agent="Mozilla/5.0"
    )

    page.goto(
        BASE_URL,
        wait_until="domcontentloaded",
        timeout=30000
    )

    page.wait_for_timeout(5000)

    html = page.content()

    # ==================================================
    # FIND TRIP OBJECTS
    # ==================================================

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

    print(
        f"Trips found: {len(matches)}"
    )

    for (
        trip_id,
        title,
        trip_type,
        start_date,
        end_date,
        location
    ) in matches:

        print("\n" + "-" * 70)

        print("ID:", trip_id)
        print("Title:", title)
        print("Type:", trip_type)
        print("Start:", start_date)
        print("End:", end_date)
        print("Location:", location)

trip_urls = []

for trip_id, title, trip_type, start_date, end_date, location in matches:

    trip_url = (
        BASE_URL.rstrip("/")
        + "/trips/"
        + trip_id
    )

    trip_urls.append(trip_url)

    print(trip_url)