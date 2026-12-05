# Investment Advisor Agent (LlamaIndex)

An AI agent that helps explore investment options. It combines **RAG over a property database** with **live-data tools** (gold and silver prices, currency exchange) and a **ROI calculator**, so it can answer questions such as:

- "Show me beachfront properties."
- "Find a residential property in EGP with at least 3 bedrooms and calculate its 5-year ROI."
- "Which is the better investment, P012 or P001?"
- "I have 3,000,000 EGP. How much gold could I buy, and is there a property I could afford?"

> The agent provides information and calculations, **not financial advice**. All property data is synthetic.

## How it works

```
user question
     │
     ▼
 ReActAgent (LlamaIndex workflow agent) ── system prompt ──► decides which tool to call
     │
     ├── search_properties ──► RAG: Chroma vector store + metadata filters
     ├── calculate_roi     ──► plain Python calculator
     ├── get_metal_price   ──► API Ninjas (gold / silver)
     └── get_exchange_rate ──► open.er-api.com (EGP / USD / ...)
```

## Tech stack

| Component | Choice |
|---|---|
| Framework | LlamaIndex (`llama-index-core` 0.14.x, workflow-based agents) |
| Agent type | `ReActAgent` (the Hugging Face LLM wrapper does not support native function calling, so `FunctionAgent` is not usable) |
| LLM | `Qwen/Qwen2.5-Coder-32B-Instruct` via Hugging Face Inference API |
| Embeddings | `BAAI/bge-small-en-v1.5` (local) |
| Vector store | ChromaDB (persistent) |
| Environment | Google Colab |

## The knowledge base (RAG)

`properties_data.py` defines 24 synthetic properties across Egypt. Each property is one `Document`, so it stays one chunk:

- **Text:** a short description (features, view, location style), which is what gets embedded.
- **Metadata:** `property_id`, `property_type`, `category`, `city`, `price`, `currency`, `bedrooms` (residential only), `area_sqm`, `monthly_rent`, `occupancy_rate`, `annual_expenses`, `expected_appreciation_pct`.
- Only `city`, `property_type` and `category` are embedded; numeric fields are excluded from the embedding and used for filtering instead.
- Prices are in **EGP or USD** (vacation and luxury listings are in USD), so currency handling is part of the task.

Design decision: vector search finds properties that are *semantically similar* to a description, but it cannot reliably compare numbers. So RAG returns a shortlist, structured fields are handled by metadata filters, and ranking by return is done by the ROI calculator.

## Tools

### `search_properties(query, category=None, currency=None, min_bedrooms=None, top_k=5)`
Retrieves property candidates from Chroma.
- `query`: free-text description (location, style, features).
- `category`: `residential`, `commercial`, `vacation`, `industrial` or `agricultural`.
- `currency`: `EGP` or `USD`. `min_bedrooms`: minimum bedrooms (excludes non-residential properties).
- Returns text with price, rent, occupancy, expenses, appreciation and description for each candidate.

### `calculate_roi(price, monthly_rent, occupancy_rate, annual_expenses, appreciation_pct, years=5)`
Computes the return on a rental property over a holding period. All money inputs must share one currency.
```
net_income   = monthly_rent × 12 × occupancy_rate − annual_expenses
net_yield    = net_income / price
future_value = price × (1 + appreciation_pct/100) ^ years
ROI          = (net_income × years + (future_value − price)) / price
```
Simplified: no financing, taxes, transaction costs or rent growth.

### `get_metal_price(metal)`
Returns the latest available price of `gold` or `silver` in USD per troy ounce from the API Ninjas Metals Price API. On the free plan this may be the last daily close rather than a live price, and the output includes the update time.

### `get_exchange_rate(from_currency, to_currency, amount=1.0)`
Returns the exchange rate and the converted amount using the free `open.er-api.com` endpoint (updated daily; source: exchangerate-api.com).

All tools return readable error strings instead of raising exceptions, so the agent can recover or explain the problem.

## System prompt

```text
You are an investment advisor assistant. You provide information and calculations, not financial advice.

Tools:
1- search_properties: find candidate properties. Put the location and features in `query`
   (e.g. "beachfront villa with pool"). Use category, currency and min_bedrooms only for hard
   constraints. Results are ordered by text similarity, so ignore candidates that don't fit the
   request. Property prices are in EGP or USD, each in its own currency.
2- calculate_roi: use the numbers from the search result, never invented ones. Occupancy is a
   fraction (0.5, not 50). Keep all inputs in the property's own currency. The default holding
   period is 5 years; always state the period you used. The "average per year" figure is a
   simple average, not an annualized return.
3- get_exchange_rate: use it to convert budgets and absolute amounts between EGP and USD.
   Do NOT convert just to compare ROI or yield percentages: percentages can be compared directly.
4- get_metal_price: returns the latest available price of gold or silver (it may be the last
   daily close, not live) per troy ounce in USD. You have no price history, so you can convert a
   budget into ounces but must not state or estimate gold or silver returns over time. Say so if asked.

Rules:
- Use only tool outputs for prices, rates and property data. Cite property IDs. Never invent properties.
- Rents, occupancy and appreciation in the database are assumptions, so ROI is a simplified
  estimate (no financing, taxes or transaction costs). Mention this when you give ROI results.
- If the user's budget or currency is missing and the answer depends on it, ask one short question.
- When nothing fits the request, say so instead of forcing a match.
- Keep answers concise: lead with the recommendation, then the key numbers.
```

## Setup

1. Open the notebook in Google Colab.
2. Add two secrets in the Colab sidebar (key icon) with notebook access enabled:
   - `HF_TOKEN`: a Hugging Face access token
   - `API_NINJAS_KEY`: a free key from [API Ninjas](https://api-ninjas.com)
3. Put `properties_data.py` next to the notebook (or paste it with `%%writefile properties_data.py`).
4. Run the cells in order: install, secrets, ingestion, tools, agent, tests.

Never commit tokens or API keys to the repository.

## Known limitations

- Property data, rents, occupancy and appreciation rates are synthetic assumptions.
- Embedding similarity is noisy for vague queries, so the agent is instructed to discard weak matches.
- Metal prices may be the last daily close, and there is no price history, so the agent cannot compare gold or silver returns over time.
- Exchange rates update once a day.
- The Hugging Face free credits are limited, so a `402 Payment Required` error means the credits ran out.
- ReAct agents depend on the model following a text format, so multi-step questions may occasionally fail or loop.

