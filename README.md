# QueryDoctor AI

An AI-powered PostgreSQL query performance diagnostic agent built with **FastAPI**, **Pydantic v2**, **psycopg3**, **Google Gemini**, **Tiger Cloud**, and **Sentry Agent Tracing**.

QueryDoctor AI inspects database schemas, runs `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)`, identifies sequential scans and costly joins, proposes composite/covering `CREATE INDEX` statements, and verifies the exact speedup inside a rolled-back transaction—so the slow baseline remains reproducible.

---

## Architecture

```text
static/index.html (Dark-mode UI + live v1/v2 toggle)
        │
        ▼  POST /api/chat
app/main.py (FastAPI + Pydantic v2)
        │  sets gen_ai.conversation.id before spans start
        ▼
app/agent.py (gemini-model + invoke_agent QueryDoctor span)
        │  calls tools inside execute_tool <tool_name> spans
        ▼
app/tools.py (inspect_schema, run_explain_analyze, verify_index_impact)
        │
        ▼  psycopg3
Tiger Cloud PostgreSQL (orders: 50,000 rows, order_items: 100,000 rows)
```

---

## Key Features & Sentry Agent Tracing

- **Sentry AI Agents & Conversations**:
  - Each chat request sanitizes `session_id` and binds `gen_ai.conversation.id` to Sentry's active scope before any `invoke_agent` or `google-genai` model spans start, grouping multi-turn chats in Sentry **Conversations**.
  - Agent runs are wrapped in `invoke_agent QueryDoctor` (`gen_ai.invoke_agent`) and tool calls in `execute_tool <tool_name>` (`gen_ai.execute_tool`).
  - Tool validation/database failures mark the active span as errored (`gen_ai.tool.error`) and call `sentry_sdk.capture_exception(err)` so Sentry's **Tool Errors** chart plots failures while still returning the error to the LLM for self-correction.
- **Live `v1` vs `v2` Comparison**:
  - **`v1` (Unoptimized Baseline)**:
    - `inspect_schema` dumps all columns across `public`, `pg_catalog`, and `information_schema` (~2,052 columns), creating a measurable input-token spike.
    - `run_explain_analyze` passes raw LLM SQL directly to `EXPLAIN`, triggering syntax errors and retry loops when markdown fences or semicolons are included.
  - **`v2` (Optimized)**:
    - `inspect_schema` scopes to requested user tables and existing indexes in `public`, cutting total tokens by ~95% (`499K` → `27K` tokens).
    - `run_explain_analyze` strips markdown fences/semicolons and enforces read-only `SELECT`/`WITH` validation.

| Metric | `v1` (`a756e4b3`) | `v2` (`5cc6c673`) | Improvement |
| :--- | :--- | :--- | :--- |
| **Total Tokens Used** | `499K tokens` | `27K tokens` | **~95% fewer tokens** |
| **Estimated Run Cost** | `$0.168` | `$0.0283` | **~83% lower cost** |
| **Root Trace Duration** | `4.06 min` | `44.80s` | **~82% faster** |
| **Schema Columns Inspected** | `2,052 columns` | `11 columns` (`2` tables) | **~99.5% smaller payload** |
| **SQL Query Execution (`EXPLAIN ANALYZE`)** | `16.175 ms` (`Seq Scan`) | `2.779 ms` (`Nested Loop`) | **5.8x SQL speedup** |

- **Zero-Mutation Index Verification**:
  - `verify_index_impact` executes `CREATE INDEX` inside an explicit transaction, measures the new `EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON)` execution time, and always executes `ROLLBACK`.

---

## Database Schema (Tiger Cloud)

- **`orders`** (`50,000` rows): `id`, `customer_id`, `region`, `status`, `total_amount`, `created_at`
- **`order_items`** (`100,000` rows): `id`, `order_id`, `sku`, `quantity`, `unit_price`

Secondary indexes on `orders.customer_id`, `orders.status`, and `order_items.order_id` are intentionally omitted so queries trigger realistic sequential scans.

---

## Setup

1. **Configure `.env`** (copy from `.env.example` if needed):
   ```env
   DATABASE_URL=postgresql://...
   GEMINI_API_KEY=your_gemini_api_key
   SENTRY_DSN=your_sentry_dsn
   AGENT_MODE=v1
   ```

2. **Install dependencies** into `.\venv`:
   ```powershell
   .\venv\Scripts\pip.exe install -r requirements.txt
   ```

---

## Running, Testing, and Stopping (PowerShell)

1. **Start the server**:
   ```powershell
   .\venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser (or use `--port 8001` if port `8000` is in use).

2. **Verify API endpoints**:
   ```powershell
   Invoke-RestMethod http://127.0.0.1:8000/api/health
   Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/mode -ContentType "application/json" -Body '{"mode":"v2"}'
   ```

3. **Stop the server**:
   - Press `Ctrl + C` in the terminal running Uvicorn, or:
     ```powershell
     Get-NetTCPConnection -LocalPort 8000 | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force }
     ```
