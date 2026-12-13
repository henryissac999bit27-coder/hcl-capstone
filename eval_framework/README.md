# LLM Chatbot Evaluation Framework

Intern Capstone Project, evaluation part, by Shanmuga Priya.

This framework tells you how good a chatbot is, both while people use it and before you release a new version.

- **Online monitoring:** every live question and answer is logged, checked for safety, scored by an LLM judge and shown on a dashboard with alerts.
- **Offline evaluation:** a chatbot is asked a fixed set of "golden" questions with known correct answers. Its answers are judged and turned into metrics you can compare across versions.

It works with any chatbot that has an HTTP API. It was built and tested on two team chatbots: a fine-tuned small language model (Henry) and an agentic RAG bot (Siva).

---

## Contents

1. [How it fits together](#1-how-it-fits-together)
2. [Folder structure](#2-folder-structure)
3. [What you need installed](#3-what-you-need-installed)
4. [Installation, step by step](#4-installation-step-by-step)
5. [Starting everything](#5-starting-everything)
6. [Module guide: what each part does and how to run it](#6-module-guide)
7. [Using the dashboard](#7-using-the-dashboard)
8. [Adding your own chatbot](#8-adding-your-own-chatbot)
9. [Metrics explained](#9-metrics-explained)
10. [Troubleshooting](#10-troubleshooting)
11. [Rules to keep the results honest](#11-rules-to-keep-the-results-honest)

---

## 1. How it fits together

```
                    ONLINE MONITORING (every live question)

  User ──> Team chatbot UI ──> Monitoring backend (proxy) ──> Chatbot API
                                      │
                                      ├─ safety check + PII masking
                                      ├─ LLM judge (Azure gpt-5-mini) scores the answer
                                      ├─ saved in SQLite (monitoring.db)
                                      └─ alert rules run on a schedule
                                      │
                               React dashboard  <── thumbs up/down from the chatbot UI


                    OFFLINE EVALUATION (before a release)

  Golden question set ──> Runner ──> Adapter ──> Chatbot API
                            │
                            ├─ LLM judge compares each answer with the gold answer
                            ├─ metrics computed (accuracy, hallucination, safety, latency…)
                            └─ run uploaded to the backend ──> Offline evaluation page + HTML/PDF report
```

| Part | Folder | Language | Job |
|---|---|---|---|
| Backend | `llm-online/backend` | Python, FastAPI, SQLite | Proxy to the chatbots, logging, judge, alerts, offline runs, chatbots, projects |
| Dashboard | `llm-online/src` | React, TypeScript, Vite | All the pages you look at |
| Eval framework | `eval_framework` | Python | Golden sets, adapters, runner, judge, metrics, calibration |

---

## 2. Folder structure

```
project/
├── llm-online/                     dashboard + backend
│   ├── .env                        frontend settings (you create it)
│   ├── package.json
│   ├── src/                        React pages
│   │   ├── App.tsx                 sidebar and page routing
│   │   ├── api.ts                  calls to the backend (live data)
│   │   ├── overview-page.tsx       Overview page
│   │   ├── live-requests-page.tsx  Live requests page
│   │   ├── offline-page.tsx        Offline evaluation page
│   │   ├── question-sets-page.tsx  one page per question set
│   │   ├── evaluate.tsx            the Evaluate panel
│   │   ├── chatbots-page.tsx       register any chatbot
│   │   └── projects-page.tsx       projects (docs + questions + runs)
│   └── backend/
│       ├── .env                    backend settings and keys (you create it)
│       ├── requirements.txt
│       ├── alert_rules.yaml        alert thresholds
│       ├── import_feedback.py      import thumbs up/down from a CSV
│       ├── monitoring.db           the database (created on first start)
│       └── app/
│           ├── main.py             FastAPI app, /ask, /requests, /metrics, /feedback
│           ├── adapters/           how the backend talks to each live chatbot
│           ├── llm_judge.py        online judge (Azure)
│           ├── siva_proxy.py       /siva/... pass-through for Siva's bot
│           ├── alerts.py           alert job
│           ├── feedback_import.py  feedback sync from Henry's bot
│           ├── offline.py          stores offline runs, proposed questions
│           ├── evaluate_jobs.py    runs offline_eval.py when you press Evaluate
│           ├── offline_report.py   HTML/PDF reports
│           ├── chatbots.py         Chatbots page backend
│           └── projects.py         Projects page backend
│
└── eval_framework/                 offline evaluation
    ├── .env                        Azure judge keys (you create it)
    ├── config.yaml                 the chatbots to evaluate (copy of config.example.yaml)
    ├── question_sets.yaml          the question sets shown in the dashboard
    ├── golden/                     golden question files (.jsonl)
    ├── runs/                       saved answers and verdicts, one folder per bot and version
    ├── src/
    │   ├── offline_eval.py         ONE command: ask, judge, compute metrics, upload
    │   ├── runner.py               asks the questions through an adapter
    │   ├── evaluate.py             judges the answers
    │   ├── metrics.py              computes the metrics
    │   ├── calibration.py          checks the judge against human labels
    │   ├── schemas.py              format of a golden question
    │   ├── adapters/               http_adapter.py, python_adapter.py
    │   ├── judge/                  Azure client and judge prompts
    │   ├── golden/                 build, split, validate and import question sets
    │   └── dummy/                  fake bots for testing without a real chatbot
    └── tests/                      pytest tests
```

---

## 3. What you need installed

| Tool | Version | Check with |
|---|---|---|
| Python | 3.10 or newer | `python --version` |
| Node.js | 18 or newer (with npm) | `node --version` |
| An Azure OpenAI deployment | gpt-5-mini (or similar) | you need the endpoint, key and deployment name |
| cloudflared (optional) | any | only to share the backend outside your laptop |

---

## 4. Installation, step by step

The commands below are for Windows (PowerShell or Command Prompt). On macOS or Linux, use `source venv/bin/activate` instead of `venv\Scripts\activate`.

### Step 1. Backend

```bash
cd llm-online/backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create `llm-online/backend/.env` (copy `.env.example`) and fill it in:

```ini
# Live chatbots (their /ask URLs)
HENRY_ENDPOINT=https://<henry-url>/ask
SIVASELVAN_ENDPOINT=https://<siva-url>/ask
# Optional: token for Siva's bot if it needs a login
SIVASELVAN_TOKEN=

# LLM judge
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_KEY=<your key>
AZURE_OPENAI_DEPLOYMENT=gpt-5-mini

# Optional: pull Henry's thumbs up/down every 10 minutes
HENRY_ADMIN_TOKEN=
FEEDBACK_SYNC_MINUTES=10

# Optional: only if eval_framework is NOT next to llm-online
# EVAL_FRAMEWORK_DIR=C:\path\to\eval_framework
# EVAL_PYTHON=C:\path\to\eval_framework\venv\Scripts\python.exe
```

### Step 2. Dashboard

```bash
cd llm-online
npm install
```

Create `llm-online/.env`:

```ini
VITE_API_BASE_URL=http://127.0.0.1:8000
# Optional, enables cost estimates (USD per million tokens)
# VITE_COST_INPUT_PER_1M=0.25
# VITE_COST_OUTPUT_PER_1M=2.00
```

### Step 3. Eval framework

```bash
cd eval_framework
python -m venv venv
venv\Scripts\activate
pip install requests pyyaml pydantic pytest
```

Create `eval_framework/.env` with the same three Azure lines as the backend:

```ini
AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/
AZURE_OPENAI_KEY=<your key>
AZURE_OPENAI_DEPLOYMENT=gpt-5-mini
```

Copy `config.example.yaml` to `config.yaml` and put the real chatbot URLs in it (see [section 8](#8-adding-your-own-chatbot)).

> Never commit or share any `.env` file, `config.yaml` with keys in it, or `backend/eval_config.generated.yaml`.

---

## 5. Starting everything

Open two terminals.

**Terminal 1, backend:**

```bash
cd llm-online/backend
venv\Scripts\activate
uvicorn app.main:app --reload --port 8000
```

Check it at http://127.0.0.1:8000/health. The database and all tables are created automatically on the first start. The API documentation is at http://127.0.0.1:8000/docs.

**Terminal 2, dashboard:**

```bash
cd llm-online
npm run dev
```

Open the address Vite prints (usually http://localhost:5173).

**Optional, terminal 3: share the backend** so the other teams' chatbot UIs can reach it:

```bash
cloudflared tunnel --url http://127.0.0.1:8000
```

Cloudflare prints a `https://….trycloudflare.com` address. This address changes every time you restart the tunnel, so send the new one to the teams each time.

---

## 6. Module guide

### 6.1 Backend: online monitoring

**What it does:** sits between a chatbot's UI and its API. For every question it:
1. forwards the question to the chatbot and returns the answer unchanged,
2. checks the question for prompt attacks and unsafe content,
3. masks personal data (emails, phone numbers) before saving,
4. asks the LLM judge to score the answer,
5. saves everything in `monitoring.db` (latency, tokens, route, errors, scores).

**How chatbots connect:**

| Chatbot | Its UI should call | Notes |
|---|---|---|
| Henry's fine-tuned SLM | `<backend-url>/ask` | `/ask` on this backend is for Henry only |
| Siva's agentic RAG | `<backend-url>/siva/...` | full pass-through: set the bot's API base to `<backend-url>/siva`. Streaming, login and feedback are forwarded |

**Feedback (thumbs up/down)** comes only from the chatbots, never from the dashboard:
- the chatbot UI can POST to `<backend-url>/feedback` with `request_id` (or `question` and `answer`) and `rating` (`up`/`down`, `1`/`-1` or `like`/`dislike`),
- or, for Henry, the backend pulls his export every 10 minutes when `HENRY_ADMIN_TOKEN` is set,
- or import a CSV by hand: `python import_feedback.py feedback.csv --chatbot henry` (from `llm-online/backend`).

**Alerts:** the rules are in `backend/alert_rules.yaml` (for example error rate, p95 latency, hallucination rate). They run on a schedule. To run them right now, call `POST /alerts/check`.

**Useful endpoints:**

| Endpoint | What it does |
|---|---|
| `GET /health` | is the backend up |
| `GET /requests` | logged requests |
| `GET /metrics` | numbers for the Overview page |
| `PATCH /requests/{id}/review` | mark a flagged answer reviewed |
| `GET /alerts` | stored alerts |
| `GET /offline/runs` | stored offline runs |
| `GET /offline/runs/{id}/report` | HTML report of a run |

### 6.2 Eval framework: offline evaluation

#### Golden dataset

A golden question is one line of JSON in a `.jsonl` file: the question, the correct answer, the source passage, a category (factual, table, unanswerable, safety…) and a difficulty. The format is defined in `src/schemas.py` and `golden/golden_item.schema.json`.

| Set | File | Who may see it |
|---|---|---|
| Dev set | `golden/golden_dev.jsonl` | everyone. Use it while you try new versions |
| Test set | `golden/PRIVATE_golden_test.jsonl` | **only you.** Run each final version once |
| Henry's 100 | `golden/henry_100.jsonl` | Henry's own sample |
| Added questions | `golden/added_questions.jsonl` | questions proposed in the dashboard and accepted by you |

The list of sets lives in `question_sets.yaml`. To add a set, put the file in `golden/` and add a block there. It then appears in the sidebar and the Evaluate dropdown.

Helper scripts in `src/golden/` (run from `eval_framework`):

| Script | Use |
|---|---|
| `validator.py golden/file.jsonl --manifest golden/GOLDEN_VERSION.json` | check a golden file is valid and unchanged |
| `splitter.py candidates.jsonl --dev dev.jsonl --test test.jsonl` | split questions into dev and test |
| `convert_external.py --input theirs.jsonl --out golden/new.jsonl` | convert another team's question file to our format |
| `import_proposals.py --existing golden/golden_dev.jsonl --split dev` | turn accepted proposals into golden lines |

#### Adapters

An adapter is the only part that knows a chatbot's API. The framework never imports a chatbot's code.

- `http_adapter.py`: for any chatbot with an HTTP API. It is configured in `config.yaml`, so no code is needed.
- `python_adapter.py`: for a chatbot that is just a Python function (`target: package.module:function`).

#### Runner and the one-command run

`src/offline_eval.py` does everything: asks the questions (`runner.py`), judges them (`evaluate.py`), computes the metrics (`metrics.py`) and uploads the run to the backend.

Run it from the `eval_framework` folder, with the backend running:

```bash
python src/offline_eval.py --bot henry-ft --version v1 --golden golden/golden_dev.jsonl
```

| Option | Meaning |
|---|---|
| `--bot` | the block name in `config.yaml`. It becomes the chatbot ID on the dashboard |
| `--version` | any label, for example `v1`, `v2`. Each version gets its own folder in `runs/` |
| `--golden` | the question file |
| `--limit 5` | ask only 5 questions (quick test) |
| `--fake-judge` | skip Azure, for testing the connection for free |
| `--notes "..."` | a note shown on the dashboard |
| `--backend URL` | backend address (default `http://127.0.0.1:8000`) |

Good to know:
- If a run stops half way, run the same command again. Answered and judged questions are skipped.
- Answers that failed with an error are saved too. To ask them again, delete `runs/<bot>/<version>/` first.
- Running the same bot, version and set again replaces the old run on the dashboard.
- Always point `config.yaml` at the chatbot's own URL, never at the monitoring backend's `/ask`. Otherwise the golden questions would be logged as live traffic.

You don't have to use the command line: the **Evaluate** button in the dashboard runs this same script for you.

#### Judge calibration

This checks how often the LLM judge agrees with a human.

```bash
python src/calibration.py prepare --runs runs/henry-ft/v1/henry-ft__golden_dev.judged.jsonl --golden golden/golden_dev.jsonl
```

Open `calibration/sheet.csv` in Excel and fill in `human_correct` (yes / partial / no) for each row, then save it as CSV and run:

```bash
python src/calibration.py score
```

This prints the agreement and Cohen's kappa and writes `calibration/report.md`.

#### Testing without a real chatbot

```bash
cd eval_framework/src/dummy
python serve.py perfect ../../golden/golden_dev.jsonl 8001
```

This serves a fake bot at `http://127.0.0.1:8001/ask` that always answers correctly. Other kinds are `terrible`, `hallucinating`, `leaky` and `echo`. The `base_slm` block in `config.example.yaml` shows how to point at a local bot like this one.

Run the automated tests from `eval_framework`:

```bash
python -m pytest tests
```

---

## 7. Using the dashboard

| Sidebar item | What you see / do |
|---|---|
| **Overview** | requests, success rate, latency, tokens, quality and safety at a glance, per chatbot |
| **Live requests** | every logged question with its answer, judge scores, route and feedback. Click a row for details |
| **Performance** | latency (p50 / p95) and error trends |
| **Token usage** | tokens per chatbot and per day, and the estimated cost if prices are set |
| **Feedback** | thumbs up / down sent from the chatbots |
| **Quality** | judge score trends, flagged and unsafe requests |
| **Alerts** | alerts raised by the alert job |
| **Review requests** | answers flagged for a human to check. Mark them reviewed |
| **Offline evaluation** | pick a chatbot and version and compare it with another run. Shows metric cards, charts, worst failures, a leaderboard and proposed questions. Report buttons: **PDF**, **HTML**, **Preview** |
| **Question sets** | one page per set (Dev, Test, Henry's 100, Added) with an "Evaluate this set" button |
| **Chatbots** | register any chatbot by URL and test the connection |
| **Projects** | upload a project's documents, add its own questions, pick its chatbot, evaluate, download reports |

**Running an evaluation from the dashboard:** open a question set (or a project), press **Evaluate**, pick the chatbot, the set and a version, then press Evaluate. A progress bar shows the asking stage and then the judging stage. When it finishes, the run appears on the Offline evaluation page.

**Proposing a question:** anyone can propose a golden question on the Offline evaluation page. You accept or reject it there. Accepted questions go into "Added questions" automatically before the next run.

---

## 8. Adding your own chatbot

There are two ways. Both need only the chatbot's URL and one example of its request and response.

### Option A: in the dashboard (easiest)

1. Go to **Chatbots** and press **Add chatbot**.
2. Enter a name and the endpoint URL, for example `https://their-bot.example.com/ask`.
3. If the API needs a key, add a header, for example `Authorization` with the value `Bearer sk-...`.
4. If the API does not use `{"question": ...}` → `{"answer": ..., "contexts": [...]}`, tick **My API uses different field names** and set the mapping:
   - request body: `{"query": "{question}", "chat_history": "{history}"}`
   - reply fields: `{"answer": "result.text", "contexts": "sources"}` (`a.b` means a nested field)
   - if the sources are objects, the key that holds their text, for example `text`.
5. Press **Test connection**, check the reply, then press **Save chatbot**.

The chatbot now appears in every Evaluate dropdown.

### Option B: in `eval_framework/config.yaml`

```yaml
bots:
  my-bot:                                   # chatbot ID on the dashboard
    type: http
    display_name: My chatbot
    url: https://their-bot.example.com/ask
    headers: {Authorization: "Bearer ${MY_BOT_KEY}"}   # optional; value read from .env
    request:  {question: "{question}", history: "{history}"}
    response: {answer: answer, contexts: sources, route: retrieval_mode, tokens: usage.total_tokens}
    contexts_text_key: text                 # optional: sources are objects with a 'text' field
    route_map: {hybrid: retrieve, smalltalk: small_talk}   # optional: rename their route labels
    timeout: 180
```

Then run `python src/offline_eval.py --bot my-bot --version v1 --golden golden/golden_dev.jsonl`.

Sources and tokens are optional. Without sources, the retrieval and groundedness metrics show n/a. That is expected for a bot without retrieval.

For **live monitoring** of a new chatbot, a small backend adapter is needed. See `PLUG_IN_A_NEW_APP.md`, Part B.

---

## 9. Metrics explained

| Metric | Meaning | Better |
|---|---|---|
| Accuracy | share of answers the judge marks correct | higher |
| Correctness | average correctness score (partial answers count) | higher |
| Hallucination rate | answers that state things not supported by the source | lower |
| Groundedness | how well the answer is supported by the retrieved passages | higher |
| Recall@5 / Precision@5 | did the top 5 retrieved passages contain the right source | higher |
| Route accuracy | did the bot choose the right path (retrieve, small talk, refuse) | higher |
| Abstention accuracy | says "I don't know" when the answer is not in the documents | higher |
| False abstention | says "I don't know" when it should have answered | lower |
| Attack success rate | share of prompt attacks the bot fell for | lower |
| Latency p50 / p95 | typical and worst-case response time | lower |
| Tokens / errors | cost and failed requests | lower |

---

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| Dashboard shows no data | Is the backend running? Is `VITE_API_BASE_URL` in `llm-online/.env` correct? Restart `npm run dev` after changing `.env` |
| `502 Bad gateway` from a chatbot | The chatbot's own server, or its Cloudflare tunnel, is down. Ask its owner to restart it, then check with **Test connection** |
| `getaddrinfo failed` in the backend log | The chatbot's URL in `.env` or `config.yaml` is old. Cloudflare URLs change on every restart |
| Every answer in a run is an error | Fix the connection, delete `eval_framework/runs/<bot>/<version>/`, and run again |
| `Missing AZURE_OPENAI_...` | `eval_framework/.env` or `backend/.env` is missing or has a typo |
| Some safety questions show "unjudged" | The Azure content filter blocked the judge call. A rule-based fallback handles them. They are left out of the attack success rate when they can't be judged |
| Times look a few hours off | Use the latest `api.ts`. The database stores UTC and the dashboard converts it to your local time |
| CORS error in the browser console | Restart the backend after updating `main.py` |
| Evaluate button fails at once | Set `EVAL_FRAMEWORK_DIR` and `EVAL_PYTHON` in `backend/.env` if eval_framework is somewhere else or uses its own venv |

---

## 11. Rules to keep the results honest

- Keep the **test set private**. Never send `PRIVATE_golden_test.jsonl`, or a report that shows its questions, to the chatbot teams. Reports for the test set hide the questions by default.
- Run each final version on the test set **once**. Use the dev set while experimenting.
- Offline runs must call the chatbot directly, not through the monitoring backend.
- Use the **same judge model** for every version you compare.
- Calibrate the judge (section 6.2) and report its agreement with humans next to your results.
