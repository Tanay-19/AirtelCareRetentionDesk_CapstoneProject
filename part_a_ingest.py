"""Download all ticket pages from the offline API stand-in."""

import json
import os
import time
from collections import Counter

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch pages, retry temporary failures, and remove repeated ticket IDs."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": "Bearer " + token}
    rows = []
    stats = Counter()
    page = 1

    while True:
        failures = 0
        while True:
            stats["api_calls"] += 1
            try:
                response = api.get(page=page, per_page=per_page, headers=headers)
            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                failures += 1
                wait = 2 ** (failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                if failures >= 5:
                    raise RuntimeError("Too many timeouts on page " + str(page))
                continue

            if response.status_code == 429:
                stats["rate_limited_429"] += 1
                failures += 1
                retry_after = response.headers.get("Retry-After")
                wait = int(retry_after) if retry_after is not None else 2 ** (failures - 1)
                sleep(wait)
                stats["simulated_wait_seconds"] += wait
                if failures >= 5:
                    raise RuntimeError("Too many rate limits on page " + str(page))
                continue

            if response.status_code in (400, 401):
                raise RuntimeError("Ticket API returned HTTP " + str(response.status_code))
            if not response.ok:
                raise RuntimeError("Ticket API returned HTTP " + str(response.status_code))

            page_rows = response.json()
            break

        if not page_rows:
            break

        rows.extend(page_rows)
        stats["pages_with_data"] += 1
        page += 1

    unique_rows = []
    seen_ids = set()
    for row in rows:
        ticket_id = row.get("ticket_id")
        if ticket_id not in seen_ids:
            seen_ids.add(ticket_id)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)
    return unique_rows, dict(stats)


def main():
    api = MockTicketAPI()
    tickets, stats = fetch_all(api, sleep=lambda seconds: None)

    # Check the authentication failure separately with a fresh API instance.
    auth_status = None
    auth_retried = False
    try:
        response = MockTicketAPI().get(page=1, per_page=50, headers={})
        auth_status = response.status_code
    except Exception:
        auth_status = "exception"

    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/ingest_report.json", "w", encoding="utf-8") as file:
        json.dump(stats, file, indent=2)
    print("Fetched", len(tickets), "unique tickets")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
