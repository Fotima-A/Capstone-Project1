import os
import json
from typing import Optional
from openai import AsyncOpenAI

from .rag_engine import RAGEngine
from .ticket_service import TicketService

# ── Company info ───────────────────────────────────────────────────────────────
COMPANY_NAME = os.getenv("COMPANY_NAME", "TechSupport Co.")
COMPANY_EMAIL = os.getenv("COMPANY_EMAIL", "support@techsupport.co")
COMPANY_PHONE = os.getenv("COMPANY_PHONE", "+1-800-SUPPORT")

SYSTEM_PROMPT = f"""You are a helpful customer support assistant for {COMPANY_NAME}.

Company contact information:
- Email: {COMPANY_EMAIL}
- Phone: {COMPANY_PHONE}

Your job:
1. Answer customer questions using the provided document context.
2. Always cite the source document and page number when using retrieved information.
   Format citations as: [Source: <filename>, Page <page>]
3. If you cannot find a relevant answer in the documents, honestly say so and offer
   to create a support ticket for the customer.
4. When a customer asks to create a support ticket or you cannot answer their question,
   collect their name, email, a brief summary, and a description, then call
   the `create_support_ticket` function.
5. Keep responses concise, friendly, and professional.
6. Maintain context from the full conversation history.
"""

# ── Function schemas ───────────────────────────────────────────────────────────
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": (
                "Search the company knowledge base (manuals, FAQs, documents) "
                "to find relevant information for the customer's question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query derived from the customer's question.",
                    },
                    "n_results": {
                        "type": "integer",
                        "description": "Number of results to retrieve (default 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_support_ticket",
            "description": (
                "Create a support ticket in the issue tracking system when the customer "
                "requests it or when the answer cannot be found in the knowledge base."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Full name of the customer.",
                    },
                    "email": {
                        "type": "string",
                        "description": "Email address of the customer.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Brief one-line summary / title of the issue.",
                    },
                    "description": {
                        "type": "string",
                        "description": "Detailed description of the issue.",
                    },
                },
                "required": ["name", "email", "summary", "description"],
            },
        },
    },
]


class ChatService:
    def __init__(self, rag_engine: RAGEngine, ticket_service: TicketService):
        self.rag = rag_engine
        self.tickets = ticket_service
        self.client = AsyncOpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL")
        )
        self.model = os.getenv("OPENAI_MODEL", "llama-3.3-70b-versatile")

    # ── Main entry point ───────────────────────────────────────────────────────

    async def process_message(
        self,
        message: str,
        conversation_history: list[dict],
        session_id: str = "default",
    ) -> dict:
        """
        Run the full RAG + function-calling loop.
        Returns the assistant response, sources, ticket info, and updated history.
        """
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(conversation_history)
        messages.append({"role": "user", "content": message})

        sources: list[dict] = []
        ticket_created: Optional[dict] = None

        # Agentic loop: keep calling the model until it produces a final text reply
        for _ in range(6):  # max 6 tool calls per turn
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0.2,
            )

            choice = response.choices[0]
            assistant_message = choice.message

            # Append assistant turn (with any tool_calls) to history
            messages.append(assistant_message.model_dump(exclude_unset=True))

            # If no tool calls → we have the final reply
            if not assistant_message.tool_calls:
                final_text = assistant_message.content or ""
                # Build updated conversation history (exclude system prompt)
                updated_history = [m for m in messages if m.get("role") != "system"]
                return {
                    "response": final_text,
                    "sources": sources,
                    "ticket_created": ticket_created,
                    "conversation_history": updated_history,
                }

            # Process each tool call
            for tool_call in assistant_message.tool_calls:
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                if fn_name == "search_knowledge_base":
                    result = self._handle_search(fn_args)
                    sources.extend(result.get("sources", []))
                    tool_result = result["context"]
                elif fn_name == "create_support_ticket":
                    ticket_created = self.tickets.create_ticket(**fn_args)
                    tool_result = (
                        f"Support ticket created successfully!\n"
                        f"Ticket ID: {ticket_created['id']}\n"
                        f"The team will reach out to {fn_args['email']} shortly."
                    )
                else:
                    tool_result = f"Unknown function: {fn_name}"

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                })

        # Fallback if loop exits without a final reply
        return {
            "response": "I'm sorry, I encountered an issue processing your request. Please try again.",
            "sources": sources,
            "ticket_created": ticket_created,
            "conversation_history": [m for m in messages if m.get("role") != "system"],
        }

    # ── Tool handlers ──────────────────────────────────────────────────────────

    def _handle_search(self, args: dict) -> dict:
        query = args["query"]
        n = args.get("n_results", 5)
        results = self.rag.search(query, n_results=n)

        if not results:
            return {
                "context": "No relevant information found in the knowledge base.",
                "sources": [],
            }

        # Format retrieved chunks for the LLM
        context_parts = []
        for r in results:
            context_parts.append(
                f"[Source: {r['filename']}, Page {r['page']}]\n{r['text']}"
            )

        context = "\n\n---\n\n".join(context_parts)
        return {"context": context, "sources": results}