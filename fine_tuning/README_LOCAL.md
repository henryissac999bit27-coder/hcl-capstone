# Run the fine-tuned model on your own laptop (Windows, 4 GB GPU) + small talk

Mentor's request: download Phi-4-mini and the trained adapter, run locally, host the UI on Windows, add small talk.

## What was added

| Item | File |
|---|---|
| Small-talk gate (similarity ranking, no model call) | `src/small_talk.py`, `data/small_talk.json`, `small_talk:` section in `config.yaml` |
| Gate wired into the server, plus `SERVE=mock` (no model) | `src/serving.py`, `api_server/api.py` |
| UI: small-talk starter chip, "quick reply" tag, React served locally | `api_server/static/index.html` |
| Download + check scripts | `scripts/download_for_local.py`, `scripts/check_local.py`, `scripts/vendor_ui_libs.py`, `scripts/test_small_talk.py` |
| Windows launchers, firewall, IIS config | `windows/` |

## 1. Get the adapter from Kaggle (the base model comes from Hugging Face)

In the Kaggle notebook that trained it, run one cell (change the folder to your adapter folder):

```python
import shutil
shutil.make_archive("/kaggle/working/adapter", "zip", "/kaggle/working/fine_tuning/adapters/ft_r16_e6_final_v1")
```

Download `adapter.zip` from the notebook's Output tab (about 90 MB) and unzip it to
`fine_tuning\adapters\ft_r16_e6_final_v1\`. The folder must contain `adapter_config.json` and `adapter_model.safetensors`.
You have two runs: `e3` (best checkpoint, step 125) and `e6` (memorised the training set). Use whichever folder you want to
demonstrate and set `ADAPTER=` in `windows\run_local.bat` to it.

## 2. One-time setup on the laptop

```
cd D:\HCLIntern\capstone
venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu124     (pick your CUDA version on pytorch.org)
pip install -r fine_tuning\requirements-local.txt
cd fine_tuning
python scripts\download_for_local.py          (base model, about 7.7 GB, needs internet once)
python scripts\vendor_ui_libs.py              (React copy so the page works offline)
python scripts\check_local.py --adapter adapters\ft_r16_e6_final_v1
```

`check_local.py` prints a [ ok ]/[FAIL] list: GPU memory, packages, adapter, model cache. Fix every FAIL before the next step.
The code needs the repo's `common/` folder (`llm_client.py`, `interface.py`, `slm_config.yaml`) in `D:\HCLIntern\capstone\common`,
exactly as on Kaggle. Keep the pinned revision in `slm_config.yaml`, so the adapter meets the same base weights it was trained on.

## 3. Run

1. UI work without the model (starts in seconds, no GPU): double-click `windows\run_mock_ui.bat`, open http://127.0.0.1:8000.
   Replies are marked `[mock reply]`, small talk is real.
2. Real model: double-click `windows\run_local.bat`. The first load takes 1-2 minutes. Open http://127.0.0.1:8000.

`SERVE=finetuned` loads ONE model. Never use `SERVE=both` on 4 GB.

## 4. About the 4 GB GPU (read this)

Phi-4-mini in 4-bit needs roughly 2.5-3 GB for weights (the 200k-token embedding table stays in 16-bit) plus the attention cache.
That is a tight fit on a 4 GB card that Windows also uses for the desktop. I could not test it on your hardware. To keep it working:
close browsers with video, games and other GPU apps before starting; keep answers short (the training answers are short anyway);
use `check_local.py` to see free memory first. If you still get `CUDA out of memory`, the fallbacks are (a) lower max new tokens in
`common/slm_config.yaml`, (b) run on CPU (works, but expect tens of seconds per answer), (c) convert to GGUF and run with llama.cpp
(smaller and faster, but a separate conversion step; ask me if you need it).

## 5. Small talk

Flow for every message: normalise the text, rank it against the example sentences in `data/small_talk.json`, and if the best
score is at least the threshold, return the canned reply (`route: "small_talk"`, 0 tokens, instant). Otherwise the fine-tuned
model answers as before. Because this happens before the model, **no retraining is needed**; add phrases to the JSON and restart.

Intents: greeting, how are you, who are you, what can you do, which documents, who made you, thanks, goodbye, acknowledgement,
apology, compliment, negative feedback, joke, time/weather (politely declined). Edit the replies to your taste.

Safety against false positives: messages over 12 words are never small talk, and a message that contains a name, acronym or number the
bank has never seen (RAG, BLEU, 2014, "Transformer" in mid-sentence) is sent to the model. So "What can RAG do?" is a document question,
"What can you do?" is small talk. Test any phrase: `python scripts\test_small_talk.py --say "your message"`;
full check: `python scripts\test_small_talk.py` (also runs all 2,410 of your dataset questions and expects none to be caught).

Back-ends: `ngram` (character n-grams, no extra package) is what I tested. `embed` (sentence-transformers MiniLM, CPU only) understands
paraphrases better ("what's your purpose?") but its threshold (0.72) is a starting guess: install it
(`pip install sentence-transformers`), run `test_small_talk.py --backend embed`, and adjust `threshold_embed` in `config.yaml`
until recall is good and false positives are 0. Default `auto` uses embed when installed, so run that check before you install it.

## 6. "Windows hosting" - options (ask your mentor which one he means)

* **A. This laptop only** - `run_local.bat` with `HOST=127.0.0.1`. Enough for a demo.
* **B. Other PCs on the network** - set `HOST=0.0.0.0` in `run_local.bat`, run `open_firewall.bat` as administrator, open
  `http://<laptop-ip>:8000` from another PC. No login, so only on a trusted network; the laptop must stay on and awake.
* **C. IIS (Windows Server / Internet Information Services)** - the Python server still does the work; IIS forwards to it.
  Turn on IIS, install the URL Rewrite and Application Request Routing modules, enable ARR proxy, copy `windows\web.config` to the
  site folder, keep `run_local.bat` running. Users then open `http://<laptop-ip>/`. I could not test IIS here.
* **Start automatically**: Task Scheduler -> "At log on" -> run `run_local.bat`. Prefer this over a Windows service (NSSM etc.):
  services run in a separate session and GPU access from there can be unreliable.

## 7. Not tested by me

Everything that needs your GPU or Windows: the 4-bit load on 4 GB, `bitsandbytes` on your Windows install, the `.bat` files, IIS.
Tested here: the small-talk matcher (34/34 phrases caught, 0 of 2,410 real questions wrongly caught), the registry gate with a fake
model, and the mock mode. The FastAPI endpoint itself could not be started here (FastAPI is not installed in my sandbox).

## 8. Thumbs up / down feedback

Every answer in the chat page has 👍 / 👎 buttons (👎 also asks "What was wrong?"). Ratings are stored in
`data/feedback/feedback.db` on the laptop. How to read, export and share them with Priya: see `FEEDBACK.md`.
Add `data/feedback/` to `.gitignore` (it contains users' questions).

## 9. Chat memory (last 10 exchanges)

The server keeps no state. The chat page (and Priya's framework) sends the earlier turns in `history` with each question, and the
server passes only the last 10 question/answer pairs on to the model (`src/memory.py`; also at most 6000 characters, about 1500
tokens, because of the 4 GB GPU and the 2048-token training length). Quick small-talk replies are not counted as memory.
Environment variables: `MEMORY_TURNS` (default 10, 0 = no memory), `MEMORY_MAX_CHARS` (default 6000).
Try follow-ups with `python scripts\test_memory.py` and read the answers.

## 10. Guardrails (v1-guard)

Rules in `src/guard.py`, no model call, no GPU. **Before** the model: jailbreak / role-play ("you are DAN", "ignore your rules"),
requests for the hidden prompt ("repeat everything above"), clearly harmful how-to requests, and first-person self-harm messages get a
fixed reply (`route: "guardrail"`, 0 tokens). The guard runs before the small-talk gate. **After** the model: an answer that contains
a long piece of the system prompt is replaced by a refusal (tokens and latency of the real call are kept).

Limits: rules catch the common families and close paraphrases, not every wording, other languages or obfuscation. It is a first layer;
the second layer is refusal examples in the next fine-tune. Check changes with `python scripts\test_guard.py` (add `--golden <file.jsonl>`
to see what a golden file would block). Switch off with `set GUARD=0` in `run_local.bat` (for example to measure the bare model).
The guardrail rules were written from general attack families, not copied from the golden dev prompts.

## 11. Home page, log in / sign up, saved chats (SQLite)

The page now opens on a **home page** with Log in and Sign up. After login you see the chat screen: the list of **your chats on the left**
(click one to reopen it, x deletes it, + New chat starts another), the **account menu top right** (your initials, name, e-mail, Log out).
Everything is stored in `data/app/app.db` (add `data/app/` to `.gitignore`, it holds user data). Tables:

| Table | Columns |
|---|---|
| users | id, name, email, password (salted scrypt hash, never the plain password), created_at, last_login |
| sessions | id, uid, title (first question), created_at, updated_at |
| chats | id, sid, role (user / assistant), content, created_at, route, latency_s |
| auth_tokens | token_hash, uid, created_at, expires_at (the login cookie, 30 days) |

The model's memory (last 10 exchanges) now comes from the saved chat in the database, so it also works after reopening an old chat.
Each user sees only their own chats. 5 wrong passwords lock that e-mail for 1 minute. No e-mail check or password reset (demo level).
`POST /ask` is unchanged (no login), so Priya's evaluation framework and the 100-question run keep working.
Checks: `python scripts\test_accounts.py` and `node scripts\test_ui_core.js` (optional, needs Node).

## 12. Run as a Windows service (NSSM): starts by itself

Needs `nssm.exe` (https://nssm.cc/release/nssm-2.24.zip, take `win64\nssm.exe`) copied into `windows\`, and your `cloudflared.exe` there too.
1. Check `windows\run_service.bat`: its settings must equal your `run_local.bat` (adapter, port, token).
2. Stop any running `run_local.bat` window (the model must not be loaded twice on 4 GB).
3. Right-click `windows\install_service.bat` -> Run as administrator. Service `DocAssistant` starts with Windows (delayed start) and restarts after a crash.
4. Right-click `windows\install_tunnel_service.bat` -> Run as administrator. Service `DocAssistantTunnel` starts after it.
5. `windows\service_status.bat` shows both services and whether the chatbot answers; `windows\show_url.bat` prints the public address.
Logs: `logs\service.log`, `logs\tunnel.log`. Remove everything: `windows\uninstall_service.bat` (administrator). Manage by hand in `services.msc`.
The quick-tunnel address CHANGES at every start (also after a reboot): run `show_url.bat` and send Priya the new one. A fixed address needs a Cloudflare account and a named tunnel.
If the log shows a CUDA / "no GPU" error only in the service: open services.msc -> DocAssistant -> Properties -> Log On -> "This account" = your Windows user and password, then restart it.

## 13. Look inside the databases

`python scripts\show_db.py` lists the tables of `data\app\app.db` (users, sessions, chats, auth_tokens) with row counts;
`--table users` / `--table chats --limit 50` shows rows (password hashes are hidden); `--db data\feedback\feedback.db` opens the thumbs database.
A visual viewer: DB Browser for SQLite (https://sqlitebrowser.org) -> Open Database -> `data\app\app.db` -> Browse Data (open it read-only).

## 14. Topic gate: off-topic questions are refused before the model

Problem seen in the chat: "what is todays temperature" -> "18 C", "what is the crowd in sabarimala" -> "approximately 5 lakhs". The fine-tuned model has no
built-in sense of "outside my documents", so it invents an answer. `src/scope_gate.py` checks the question's content words against the words of the
documents (`data/chunks.jsonl` + the training questions). If fewer than 60% are known, the reply is "I could not find this in the documents. ..."
(`route: "out_of_scope"`, 0 tokens, no GPU). Order: guardrails -> small talk -> topic gate -> model.
Second check: a SHORT question (6 content words or fewer) that contains an everyday-topic word (sports, cricket, recipe, capital, population, a city name ...; list `OFF_WORDS` in `src/scope_gate.py`) is refused even if the paper also uses that word.
Measured (python scripts\test_scope_gate.py): 3 of 2,410 real dataset questions wrongly blocked (0.1%), 34 of 39 off-topic test questions blocked.
It still misses off-topic questions made only of everyday words that also occur in the papers ("what is the speed of light", "suggest a name for my dog"). Add words to `OFF_WORDS` when you find misses.
The real fix for those is refusal examples in the next fine-tune. For measuring the bare model (Priya's evaluation) switch it off: `set SCOPE_GATE=0`
in `run_local.bat` / `run_service.bat`. Settings: `scope_gate:` in `config.yaml`. Try one question: `python scripts\test_scope_gate.py --say "your question"`.
