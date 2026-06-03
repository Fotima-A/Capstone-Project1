"""
Gradio frontend for the Customer Support RAG system.
Compatible with Gradio 5.x
"""

import importlib
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import requests

try:
    import requests
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "The requests package is required to run this frontend. Install it with `pip install requests`."
    ) from exc

try:
    dotenv = importlib.import_module("dotenv")
    load_dotenv = dotenv.load_dotenv
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "The python-dotenv package is required to run this frontend. Install it with `pip install python-dotenv`."
    ) from exc

try:
    gr = importlib.import_module("gradio")
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "The gradio package is required to run this frontend. Install it with `pip install gradio`."
    ) from exc

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
COMPANY_NAME = os.getenv("COMPANY_NAME", "My Company")

def _chat(message: str, history_state: list):
    try:
        resp = requests.post(
            f"{BACKEND_URL}/chat",
            json={"message": message, "conversation_history": history_state},
            timeout=60,
        )
        resp.raise_for_status()
        data = resp.json()
        return (
            data["response"],
            data["conversation_history"],
            data.get("sources", []),
            data.get("ticket_created"),
        )
    except requests.exceptions.ConnectionError:
        return "⚠️ Cannot connect to backend. Make sure FastAPI is running.", history_state, [], None
    except Exception as e:
        return f"⚠️ Error: {str(e)}", history_state, [], None


def _upload_doc(file):
    if file is None:
        return "No file selected."
    try:
        with open(file, "rb") as f:
            resp = requests.post(
                f"{BACKEND_URL}/upload-document",
                files={"file": (os.path.basename(file), f)},
                timeout=120,
            )
        resp.raise_for_status()
        data = resp.json()
        return f"✅ {data['message']} ({data['chunks']} chunks indexed)"
    except Exception as e:
        return f"❌ Upload failed: {str(e)}"


def _list_docs():
    try:
        resp = requests.get(f"{BACKEND_URL}/documents", timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if not data["documents"]:
            return "No documents indexed yet."
        lines = [f"📄 **{d['filename']}** — {d['chunks']} chunks" for d in data["documents"]]
        lines.append(f"\n**Total chunks:** {data['total_chunks']}")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ Error: {str(e)}"


def _format_sources(sources: list) -> str:
    if not sources:
        return ""
    seen = set()
    lines = ["**📚 Sources used:**"]
    for s in sources:
        key = f"{s['filename']}-p{s['page']}"
        if key not in seen:
            seen.add(key)
            lines.append(f"- 📄 `{s['filename']}` — Page {s['page']} (relevance: {s['score']:.0%})")
    return "\n".join(lines)


def _format_ticket(ticket: dict) -> str:
    if not ticket:
        return ""
    icon = {"github": "🐙", "trello": "📋", "local": "💾"}.get(ticket.get("backend", "local"), "🎫")
    url_line = f"\n- **URL:** {ticket['url']}" if ticket.get("url") else ""
    return (
        f"\n\n---\n🎫 **Support Ticket Created** {icon}\n"
        f"- **Ticket ID:** `{ticket['id']}`\n"
        f"- **Status:** {ticket.get('status', 'open')}{url_line}"
    )


def chat_fn(message, history, history_state):
    if not message or not message.strip():
        return history, history_state, ""
    response, new_state, sources, ticket = _chat(message, history_state)
    full_response = response + _format_ticket(ticket) if ticket else response
    history = history or []
    history.append({"role": "user", "content": message})
    history.append({"role": "assistant", "content": full_response})
    return history, new_state, _format_sources(sources)


def clear_fn():
    return [], [], ""


def build_ui():
    with gr.Blocks(title=f"{COMPANY_NAME} Support") as demo:

        history_state = gr.State([])

        gr.HTML(f"""
        <div style="background: linear-gradient(135deg, #0f4c81, #1a6eb5);
                    border-radius: 12px; padding: 24px 32px; margin-bottom: 16px; color: white;">
            <h1 style="margin:0; font-size:1.8rem;">🤖 {COMPANY_NAME} — Customer Support</h1>
            <p style="margin:6px 0 0; opacity:0.85;">
                Ask questions about our products, or request a support ticket.
            </p>
        </div>
        """)

        with gr.Tabs():

            with gr.Tab("💬 Chat"):
                chatbot = gr.Chatbot(
                    value=[],
                    height=450,
                    type="messages",
                    show_label=False,
                    bubble_full_width=False,
                )

                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="Ask a question or say 'I need a support ticket'…",
                        show_label=False,
                        scale=5,
                        container=False,
                    )
                    send_btn = gr.Button("Send ➤", variant="primary", scale=1)
                    clear_btn = gr.Button("🗑 Clear", variant="stop", scale=1)

                sources_out = gr.Markdown(label="Sources", value="")

                gr.Examples(
                    examples=[
                        ["What is a variable in Python?"],
                        ["How do I write a for loop in Python?"],
                        ["What is the quadratic formula?"],
                        ["I need a support ticket please."],
                        ["What are your contact details?"],
                    ],
                    inputs=msg_box,
                    label="💡 Example questions",
                )

                send_btn.click(
                    fn=chat_fn,
                    inputs=[msg_box, chatbot, history_state],
                    outputs=[chatbot, history_state, sources_out],
                ).then(fn=lambda: "", outputs=msg_box)

                msg_box.submit(
                    fn=chat_fn,
                    inputs=[msg_box, chatbot, history_state],
                    outputs=[chatbot, history_state, sources_out],
                ).then(fn=lambda: "", outputs=msg_box)

                clear_btn.click(fn=clear_fn, outputs=[chatbot, history_state, sources_out])

            with gr.Tab("📂 Documents"):
                gr.Markdown("### Upload Documents to the Knowledge Base")
                gr.Markdown("Supported: **PDF**, **DOCX**, **TXT**")
                file_input = gr.File(
                    label="Choose a file",
                    file_types=[".pdf", ".docx", ".txt"],
                    type="filepath",
                )
                upload_btn = gr.Button("⬆ Upload & Index", variant="primary")
                upload_status = gr.Markdown("")
                gr.Markdown("---\n### Indexed Documents")
                refresh_btn = gr.Button("🔄 Refresh")
                doc_list = gr.Markdown(_list_docs())
                upload_btn.click(_upload_doc, inputs=file_input, outputs=upload_status)
                refresh_btn.click(_list_docs, outputs=doc_list)

            with gr.Tab("ℹ️ About"):
                gr.Markdown(f"""
### About this System
**RAG-powered Customer Support** for **{COMPANY_NAME}**

#### How it works
1. Documents are chunked and stored in ChromaDB vector store
2. Your question retrieves the most relevant chunks
3. GPT-4o-mini uses function calling to compose an answer
4. Sources are always cited (filename + page number)
5. If no answer found → support ticket is created

#### Contact
- 📧 {os.getenv("COMPANY_EMAIL", "support@mycompany.com")}
- 📞 {os.getenv("COMPANY_PHONE", "+1-800-SUPPORT")}
                """)

    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="0.0.0.0", server_port=int(os.getenv("GRADIO_PORT", 7860)))