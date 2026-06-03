import os
import json
import uuid
import datetime
from typing import Optional
import requests


class TicketService:
    """
    Creates support tickets.
    Supports: GitHub Issues, Trello, or local JSON file (mock).
    Set TICKET_BACKEND env var to: 'github' | 'trello' | 'local'
    """

    def __init__(self):
        self.backend = os.getenv("TICKET_BACKEND", "local").lower()
        self.local_store = "./tickets.json"

    # ── Public API ─────────────────────────────────────────────────────────────

    def create_ticket(
        self,
        name: str,
        email: str,
        summary: str,
        description: str,
    ) -> dict:
        ticket_data = {
            "id": str(uuid.uuid4())[:8].upper(),
            "name": name,
            "email": email,
            "summary": summary,
            "description": description,
            "created_at": datetime.datetime.utcnow().isoformat() + "Z",
            "status": "open",
        }

        if self.backend == "github":
            return self._create_github_issue(ticket_data)
        elif self.backend == "trello":
            return self._create_trello_card(ticket_data)
        else:
            return self._create_local_ticket(ticket_data)

    # ── GitHub Issues ──────────────────────────────────────────────────────────

    def _create_github_issue(self, ticket: dict) -> dict:
        token = os.getenv("GITHUB_TOKEN")
        repo = os.getenv("GITHUB_REPO")  # e.g. "owner/repo-name"

        if not token or not repo:
            raise ValueError(
                "GITHUB_TOKEN and GITHUB_REPO env vars are required for GitHub backend."
            )

        body = (
            f"**Ticket ID:** {ticket['id']}\n"
            f"**Customer Name:** {ticket['name']}\n"
            f"**Customer Email:** {ticket['email']}\n"
            f"**Created At:** {ticket['created_at']}\n\n"
            f"---\n\n"
            f"### Description\n\n{ticket['description']}"
        )

        response = requests.post(
            f"https://api.github.com/repos/{repo}/issues",
            headers={
                "Authorization": f"token {token}",
                "Accept": "application/vnd.github+json",
            },
            json={
                "title": f"[Support] {ticket['summary']}",
                "body": body,
                "labels": ["customer-support"],
            },
            timeout=10,
        )

        if response.status_code == 201:
            data = response.json()
            return {
                **ticket,
                "url": data["html_url"],
                "issue_number": data["number"],
                "backend": "github",
            }
        else:
            raise RuntimeError(
                f"GitHub API error {response.status_code}: {response.text}"
            )

    # ── Trello ─────────────────────────────────────────────────────────────────

    def _create_trello_card(self, ticket: dict) -> dict:
        api_key = os.getenv("TRELLO_API_KEY")
        api_token = os.getenv("TRELLO_TOKEN")
        list_id = os.getenv("TRELLO_LIST_ID")

        if not all([api_key, api_token, list_id]):
            raise ValueError(
                "TRELLO_API_KEY, TRELLO_TOKEN, TRELLO_LIST_ID env vars required."
            )

        desc = (
            f"**Ticket ID:** {ticket['id']}\n"
            f"**Name:** {ticket['name']}\n"
            f"**Email:** {ticket['email']}\n"
            f"**Created:** {ticket['created_at']}\n\n"
            f"{ticket['description']}"
        )

        response = requests.post(
            "https://api.trello.com/1/cards",
            params={
                "key": api_key,
                "token": api_token,
                "idList": list_id,
                "name": f"[{ticket['id']}] {ticket['summary']}",
                "desc": desc,
            },
            timeout=10,
        )

        if response.status_code == 200:
            data = response.json()
            return {
                **ticket,
                "url": data["url"],
                "card_id": data["id"],
                "backend": "trello",
            }
        else:
            raise RuntimeError(
                f"Trello API error {response.status_code}: {response.text}"
            )

    # ── Local JSON (mock) ──────────────────────────────────────────────────────

    def _create_local_ticket(self, ticket: dict) -> dict:
        tickets = []
        if os.path.exists(self.local_store):
            with open(self.local_store, "r") as f:
                tickets = json.load(f)

        tickets.append(ticket)

        with open(self.local_store, "w") as f:
            json.dump(tickets, f, indent=2)

        return {**ticket, "backend": "local", "url": f"./tickets.json#{ticket['id']}"}

    def get_all_tickets(self) -> list[dict]:
        """Returns local tickets (only for local backend)."""
        if not os.path.exists(self.local_store):
            return []
        with open(self.local_store, "r") as f:
            return json.load(f)