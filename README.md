# WATSON — Personal AI Command Center Orchestrator

WATSON is a self-hosted personal AI executive assistant built with **Google ADK (`google-adk`)** and **Gemini**. It uses **Notion** as its persistent memory, **Gmail & Google Calendar** (optional) for email and scheduling, and **Telegram** (text + voice notes) as its primary mobile interface.

It also ships with:
- **Time-aware daily briefings** (`digest_cron.py`) for Morning, Midday, and Evening — runnable locally or automatically via **GitHub Actions**.
- **24/7 Cloud Webhook + REST Bridge + Remote MCP Server** (`telegram_bot.py` on Render or any ASGI host) with stateless **OAuth 2.1 + PKCE** so external AI clients (like Claude or ChatGPT) can read/write your Notion context or talk directly to WATSON.

---

## Features

- **Telegram Text & Voice Ingestion:** Send quick notes, pasted chats, or voice memos. WATSON transcribes audio natively with Gemini, classifies the domain, logs structured notes to Notion, and extracts actionable tasks/blockers.
- **Natural-Language Retrieval:** Ask for open tasks, blockers (`Waiting On`), project status, upcoming calendar events, or unread emails in plain text.
- **Built-In Safety Guardrails:**
  - **Email Safety:** Always creates a Gmail draft and shows recipient, subject, and body for confirmation before sending (unless you explicitly write `"send immediately"`).
  - **Calendar Deletion Safety:** Always confirms event title and date/time before deleting.
  - **Single-User Lockdown:** Only responds to your numeric `ALLOWED_TELEGRAM_USER_ID`.
- **Resilient Model Fallback & Retries:** Automatically retries transient HTTP errors (`429`, `5xx`) with exponential backoff and falls back across your configured Gemini model chain.
- **Zero-Hardcoding Configuration:** Customize your assistant name, domains, timezone, and Gemini models entirely through environment variables.

---

## Architecture Overview

```mermaid
flowchart LR
    User["You (Telegram Text / Voice)"] -->|Polling or Webhook| Bot["telegram_bot.py"]
    Cron["GitHub Actions / Cron"] --> Digest["digest_cron.py"]
    ExtAI["External AI Clients (Claude / ChatGPT)"] -->|OAuth 2.1 + MCP / Bearer REST| Bot

    Bot --> Agent["agent/agent.py (Google ADK + Gemini Model Chain)"]
    Digest --> Agent

    Agent -->|httpx Async REST| Notion["Notion API (Projects, Tasks, Notes)"]
    Agent -->|OAuth 2.0 Refresh Token| GWS["agent/google_workspace.py (Gmail & Calendar)"]
    Bot -->|Direct Bridge / MCP Helpers| Notion
    Digest -->|Telegram Bot API| User
```

---

## Repository Structure

```text
.
├── agent/
│   ├── __init__.py              # Exports agent module for ADK discovery
│   ├── agent.py                 # ADK LlmAgent, Notion REST tools, schema cache, model fallback
│   └── google_workspace.py      # Gmail & Google Calendar tools + OAuth 2.0 token caching
├── .github/
│   └── workflows/
│       └── digest.yml           # GitHub Actions cron workflow (3x daily + manual trigger)
├── telegram_bot.py              # Telegram bot (polling/webhook) + REST bridge + OAuth 2.1 MCP server
├── digest_cron.py               # Time-aware Morning / Midday / Evening briefing CLI & sender
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
├── .gitignore                   # Ignores .env, .venv/, __pycache__/, .adk/, *.log
└── .gitattributes               # Auto text/LF normalization
```

---

## Setup Guide

### Step 1: Prerequisites & API Credentials

You will need **Python 3.11+** and the following credentials:

1. **Google AI Studio API Key (Required)**
   - Visit [Google AI Studio](https://aistudio.google.com/) and create an API key.
   - Save it for `GOOGLE_API_KEY` and `GEMINI_API_KEY`.

2. **Telegram Bot Token (Required)**
   - Open Telegram, message [@BotFather](https://t.me/BotFather), and run `/newbot`.
   - Follow the prompts to name your bot and copy the HTTP API token as `TELEGRAM_BOT_TOKEN`.

3. **Notion Internal Integration Token (Required)**
   - Go to [Notion My Integrations](https://www.notion.so/profile/integrations) and click **New integration**.
   - Select your workspace, grant **Read**, **Update**, and **Insert** content capabilities, and copy the Internal Integration Secret as `NOTION_TOKEN_PERSONAL`.

4. **Google Workspace OAuth 2.0 Credentials — Gmail & Calendar (Optional)**
   - Skip this if you only want Notion + Telegram; WATSON automatically disables Gmail/Calendar tools when these variables are empty.
   - In [Google Cloud Console](https://console.cloud.google.com/), create a project and enable **Gmail API** and **Google Calendar API**.
   - Configure the **OAuth consent screen** and create an **OAuth 2.0 Client ID** (Web application, with redirect URI `https://developers.google.com/oauthplayground` if using OAuth Playground).
   - Open [Google OAuth 2.0 Playground](https://developers.google.com/oauthplayground/), click the gear icon (top right), check **Use your own OAuth credentials**, and enter your Client ID & Client Secret.
   - Authorize these two scopes:
     - `https://www.googleapis.com/auth/gmail.modify`
     - `https://www.googleapis.com/auth/calendar`
   - Exchange the authorization code for tokens and copy the **Refresh Token** as `GOOGLE_REFRESH_TOKEN`.
   - *Tip:* Publish your OAuth consent screen to **Production** (instead of Testing) so your refresh token does not expire every 7 days.

---

### Step 2: Create the Three Notion Databases

Create three databases in your Notion workspace with the following names and properties. Make sure your `Domain` Select options match `WATSON_DOMAINS` in `.env` (default: `Work`, `Personal`, `General`).

#### 1. `Projects`
| Property Name | Type | Notes |
| :--- | :--- | :--- |
| `Name` | Title | Project name |
| `Domain` | Select | e.g., `Work`, `Personal`, `General` |
| `Status` | Status | Include `Done` (plus e.g. `Active`, `On Hold`) |
| `Context Summary` | Text (`rich_text`) | Short high-level project summary |

#### 2. `Tasks and Pre-requisites` *(also matched as `Tasks & Prerequisites`)*
| Property Name | Type | Notes |
| :--- | :--- | :--- |
| `Name` | Title | Task title |
| `Domain` | Select | Same options as `Projects` |
| `Projects` | Relation | Relation to `Projects` database |
| `Status` | Status | Include `Done` (and optionally `Todo`, `Waiting`) |
| `Due Date` | Date | Optional deadline |
| `Waiting On` | Text (`rich_text`) | Person or prerequisite blocking this task |
| `Last Pinged` | Date or Text | When you last followed up on a blocker |
| `Context Summary` | Text (`rich_text`) | Brief notes or priority context |
| `Priority` | Select *(optional)* | Used by the REST Bridge / MCP `log_domain_update` tool if present |

#### 3. `Context & Notes` *(also matched as `Context and Notes`)*
| Property Name | Type | Notes |
| :--- | :--- | :--- |
| `Title` | Title | Concise note title |
| `Domain` | Select | Same options as `Projects` |
| `Projects` | Relation | Relation to `Projects` database |
| `Source` | Select | e.g., `Telegram`, `Claude`, `ChatGPT`, `Meeting` |
| `Key Takeaways` | Text (`rich_text`) | Summary of key decisions and action items |
| `Raw Dump` | Text (`rich_text`) | Optional short raw text (long transcripts are stored in the page body) |

#### Connect Your Notion Integration
For **each** of the three databases (or their shared parent page):
1. Click the **`...`** menu in the top-right corner of the Notion page.
2. Select **Connections** → **Connect to** → choose your integration.

---

### Step 3: Clone, Install & Configure `.env`

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
```

Activate the virtual environment:
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```

Install dependencies and copy the environment template:
```bash
pip install -r requirements.txt
cp .env.example .env
```
*(On Windows PowerShell, run `Copy-Item .env.example .env`.)*

Edit `.env` and fill in your credentials, plus your preferred personalization settings:
- `USER_TIMEZONE` — Any valid IANA timezone (e.g., `America/New_York`, `Europe/London`, `Asia/Manila`, `UTC`).
- `WATSON_DOMAINS` — Comma-separated Notion domains (e.g., `Work,Personal,General`). Slash shortcuts are generated automatically from each domain's first letter (`/w`, `/p`, `/g`).
- `ASSISTANT_NAME` — Optional custom name (default: `WATSON`).
- Leave `ALLOWED_TELEGRAM_USER_ID=` blank for the first run so Setup Mode can tell you your numeric ID.

Verify that all modules import cleanly:
```bash
python -c "import agent.agent, telegram_bot, digest_cron; print('ALL_IMPORTS_OK')"
```

---

### Step 4: Run Locally & Pair Your Telegram Account

1. Make sure `RENDER_EXTERNAL_URL` is **not** set in `.env`, then start the bot in polling mode:
   ```bash
   python telegram_bot.py
   ```
2. Open your bot in Telegram and send `/start`.
   - Because `ALLOWED_TELEGRAM_USER_ID` is blank, the bot replies with your numeric Telegram User ID.
3. Add `ALLOWED_TELEGRAM_USER_ID=<your-numeric-id>` to `.env` and restart `python telegram_bot.py`.
4. Send `/start` again — you should see `WATSON Command Center Orchestrator online.`

#### Try It Out
- **Ingest a note + task:** `/w Synced with Alex; finalize Q4 roadmap by Friday, waiting on budget numbers from Sara.`
- **Voice memo:** Record and send a voice note directly in Telegram.
- **Query your Command Center:** `What tasks are open in Work?` or `What's on my calendar tomorrow?`
- **Safe email draft:** `Draft an email to alex@example.com about tomorrow's sync` (WATSON creates a draft and asks for confirmation before sending unless you explicitly write `"send immediately"`).

---

## Automated Daily Briefings (`digest_cron.py` & GitHub Actions)

`digest_cron.py` automatically picks a briefing window based on your configured `USER_TIMEZONE`:

| Mode | Local Time Window | Notion Focus | Calendar Window | Gmail Focus |
| :--- | :--- | :--- | :--- | :--- |
| `morning` | `< 10:00` | Overdue/due today tasks, priorities by domain, `Waiting On` blockers | Full day today | Top 5 unread non-promo/social inbox emails |
| `midday` | `10:00 – 16:59` | Uncompleted tasks due today or overdue by domain | Remaining events today | Top 5 unread inbox emails (highlighting last 8h) |
| `evening` | `>= 17:00` | Open tasks remaining today + `Waiting On` blockers | Full day tomorrow | Top 5 unread inbox emails needing follow-up |

### Test Locally
```bash
# Preview without sending to Telegram
python digest_cron.py --dry-run

# Test a specific mode
python digest_cron.py --mode morning --dry-run
python digest_cron.py --mode midday --dry-run
python digest_cron.py --mode evening --dry-run

# Send a real Telegram briefing
python digest_cron.py
```

### Automate with GitHub Actions
1. Fork or push your configured repository to GitHub (never commit `.env`).
2. Update the UTC `cron` schedules in `.github/workflows/digest.yml` to match your local morning, midday, and evening times.
3. In your GitHub repository, go to **Settings → Secrets and variables → Actions**:
   - Under **Secrets**, add:
     - `GOOGLE_API_KEY`
     - `GEMINI_API_KEY`
     - `TELEGRAM_BOT_TOKEN`
     - `ALLOWED_TELEGRAM_USER_ID`
     - `NOTION_TOKEN_PERSONAL`
     - *(Optional)* `GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REFRESH_TOKEN`
   - Under **Variables** *(optional)*, add:
     - `USER_TIMEZONE` (e.g., `America/New_York`)
     - `WATSON_DOMAINS` (e.g., `Work,Personal,General`)
     - `ASSISTANT_NAME` (e.g., `WATSON`)
4. Go to the **Actions** tab → **Command Center Digest** → **Run workflow** to test immediately.

---

## Cloud Deployment (Render): Webhooks, REST Bridge & Remote MCP

To run WATSON 24/7 as a web service (e.g., on [Render](https://render.com/)):

1. Create a new **Web Service** pointing to your repository:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `python telegram_bot.py`
2. Add your `.env` variables in the Render dashboard, plus:
   - `RENDER_EXTERNAL_URL=https://your-service-name.onrender.com` *(Render sets this automatically)*
   - `WATSON_BRIDGE_SECRET=<long-random-secret>` *(required to enable the REST Bridge and Remote MCP server)*
3. When `RENDER_EXTERNAL_URL` is set, `telegram_bot.py` automatically switches from polling to a Starlette/Uvicorn ASGI server that:
   - Warms the Notion database schema cache on startup.
   - Registers your Telegram webhook at `{RENDER_EXTERNAL_URL}/{TELEGRAM_TOKEN}`.
   - Serves `GET /` → `{"status": "ok"}`.

### REST Bridge Endpoints
Authenticated with `Authorization: Bearer <WATSON_BRIDGE_SECRET>` (targets `WATSON_BRIDGE_DOMAIN`, defaulting to your first configured domain):
- `GET /api/bridge/context` — Returns open tasks (`Status != Done`) and recent notes for your bridge domain.
- `POST /api/bridge/log` — Logs a note and optional tasks:
  ```json
  {
    "summary": "Finalized Q4 roadmap milestones.",
    "source": "ChatGPT",
    "tasks": [
      {
        "title": "Share updated deck",
        "priority": "High",
        "due_date": "2026-11-25",
        "waiting_on": "Alex"
      }
    ]
  }
  ```

### Remote MCP Server (OAuth 2.1 + PKCE)
Point any MCP client that supports Streamable HTTP + OAuth 2.1 (such as Claude or ChatGPT) to:
```text
https://your-service-name.onrender.com/mcp
```
The server provides RFC 8414 / RFC 9728 discovery, stateless Dynamic Client Registration (`/oauth/register`), a browser approval screen (`/oauth/authorize`) where you enter your `WATSON_BRIDGE_SECRET`, and PKCE `S256` token exchange (`/oauth/token`).

Exposed MCP tools:
- `get_domain_context` — Fetches open tasks and recent notes for `WATSON_BRIDGE_DOMAIN`.
- `log_domain_update` — Logs a summary note and optional tasks under `WATSON_BRIDGE_DOMAIN`.
- `ask_watson` — Sends any prompt directly to the full WATSON orchestrator agent (Notion + Gmail + Calendar) using a persistent `gemini-mcp` session.

---

## Environment Variables Reference

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `NOTION_TOKEN_PERSONAL` | **Yes** | — | Notion internal integration secret. |
| `GOOGLE_API_KEY` / `GEMINI_API_KEY` | **Yes** | — | Google AI Studio / Gemini API key. |
| `TELEGRAM_BOT_TOKEN` | **Yes** | — | Telegram bot token from `@BotFather`. |
| `ALLOWED_TELEGRAM_USER_ID` | **Yes** *(after setup)* | — | Numeric Telegram user ID allowed to interact with the bot. Leave blank on first run to use `/start` Setup Mode. |
| `ASSISTANT_NAME` | No | `WATSON` | Assistant display name used in prompts, `/start`, and OAuth UI. |
| `WATSON_DOMAINS` | No | `Work,Personal,General` | Comma-separated Notion `Domain` options. |
| `WATSON_BRIDGE_DOMAIN` | No | First domain in `WATSON_DOMAINS` | Domain targeted by `/api/bridge/*` and MCP domain tools. |
| `USER_TIMEZONE` | No | `UTC` | IANA timezone for Calendar, prompts, and briefing windows (e.g., `America/New_York`, `Asia/Manila`). |
| `GEMINI_MODELS` | No | `gemini-3.8-flash,gemini-3.5-flash-lite,gemini-4-hydrogen` | Comma-separated Gemini model fallback chain. |
| `GOOGLE_CLIENT_ID` | No | — | Google OAuth 2.0 client ID for Gmail & Calendar. |
| `GOOGLE_CLIENT_SECRET` | No | — | Google OAuth 2.0 client secret for Gmail & Calendar. |
| `GOOGLE_REFRESH_TOKEN` | No | — | Google OAuth 2.0 refresh token for Gmail & Calendar. |
| `RENDER_EXTERNAL_URL` | No | — | Public HTTPS base URL. Setting this switches `telegram_bot.py` from polling to ASGI webhook/bridge/MCP mode. |
| `PORT` | No | `10000` | HTTP port in ASGI mode. |
| `WATSON_BRIDGE_SECRET` | No *(required for Bridge/MCP)* | — | Bearer secret and HMAC signing key for `/api/bridge/*`, `/oauth/*`, and `/mcp`. |

---

## Troubleshooting

- **`RuntimeError: NOTION_TOKEN_PERSONAL is not set`:** Make sure `.env` exists in the project root and `NOTION_TOKEN_PERSONAL` is filled in.
- **Notion search returns 0 databases:** Open each of your three Notion databases → `...` → **Connections** → attach your Notion integration.
- **Google OAuth `invalid_grant` errors:** If your Google Cloud OAuth consent screen is in **Testing** mode, refresh tokens expire after 7 days. Publish the app or generate a new refresh token and update `GOOGLE_REFRESH_TOKEN`.
- **Bridge or MCP returns `401 Unauthorized` or `500 WATSON_BRIDGE_SECRET is not configured`:** Set a strong random `WATSON_BRIDGE_SECRET` in your environment variables.
- **Windows headless runs (`pythonw.exe`):** Output is automatically written to `watson.log` in the project root when `stdout`/`stderr` are unavailable.
