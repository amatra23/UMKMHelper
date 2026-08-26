# Dapur Bu Sari — AI Customer Service Assistant for UMKM

WizAI AI Builder Challenge submission, **Option 1: UMKM Customer Service**
Muhammad Rafli Arrasyid

A WhatsApp assistant for a small Indonesian frozen food and catering business. It answers
questions about products, prices, delivery, payment, and order status automatically around
the clock, and **hands the conversation to a human** as soon as a decision needs a person.

Live prototype: [umkmassist.streamlit.app](https://umkmassist.streamlit.app/)


## Architecture

```
customer message
   |
[1] Router — LLM, JSON output
    intent, products and quantities, order number, needs a human?,
    and the question rewritten so it stands on its own
   |
[2] Deterministic tools — plain Python
    kb.build_quote()   -> order total computed from real catalogue prices
    orders.lookup()    -> order status (simulated courier API)
   |
[3] Scored retrieval — Chroma + Gemini embeddings
    pull the relevant shop information, drop anything below the threshold
   |
[4] Reply writer — LLM, streaming
    turns the facts above into something a shop admin would type
```

| File | Contents |
|---|---|
| `app.py` | The whole assistant: router, retrieval, prompts, reporting, and the chat UI |
| `kb.py` | Structured product catalogue, shop policies, and the price calculator |
| `orders.py` | Simulated order tracking system |
| `requirements.txt` | Must sit in the repo root |

**Guardrails.**

- Prices never come out of the model without going through the catalogue. `build_quote()`
  computes them and the model only reads the number back.
- Retrieval uses a relevance threshold. When nothing matches, the assistant says it will
  check with the owner instead of attaching the nearest document and improvising.
- Complaints, refunds, and price negotiation are flagged for the admin. The assistant is
  barred from promising compensation or discounts.
- A quantity is never mistaken for an order number.
  through Meta or via a local provider such as Qontak or Wati.

The pipeline at the top of `app.py` stays as it is.
