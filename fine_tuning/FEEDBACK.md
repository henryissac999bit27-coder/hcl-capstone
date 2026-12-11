# Thumbs up / thumbs down feedback

## What happens
Every answer in the chat page has 👍 and 👎. 👎 also offers an optional reason (Wrong answer / Made something up / Incomplete / Off-topic).
Clicking the same thumb again takes the rating back; clicking the other one changes it. The page sends the rating to
`POST /feedback`, and the server stores it in **one SQLite file: `fine_tuning/data/feedback/feedback.db`**
(created on the first start; a single file, no database server, safe for several users at once).
It works in mock mode too, so you can test it without the model.

One row = one rated answer:

| column | meaning |
|---|---|
| `rating` | 1 = thumbs up, -1 = thumbs down |
| `reason` | for thumbs down only: wrong, made_up, incomplete, off_topic |
| `question`, `answer` | the exact texts the user saw |
| `normalized_question` | question in lower case without punctuation, for matching with the golden dataset |
| `history_json` | earlier turns of that conversation (for multi-turn questions) |
| `route` | `small_talk` for quick replies, empty for model answers (filter small talk out when evaluating the model) |
| `system`, `adapter_run` | which system and which adapter run produced the answer (e.g. `ft_r16_e6_final_v1`) |
| `latency_s`, `created_at`, `updated_at`, `session_id`, `message_id`, `source`, `comment` | the rest. `source` is `ui` for the chat page |

No names or IP addresses are stored. Questions are stored, so do not put the file in Git: add `data/feedback/` to `.gitignore`.

## Getting the data out (for you and for Priya)

1. **On the laptop (simplest, no network):**
   `python scripts\export_feedback.py` writes `results\feedback_<date>.csv` and `.jsonl` and prints a summary
   (thumbs-up rate overall, by route, by adapter run, thumbs-down reasons). Useful options: `--rating -1` (only thumbs down),
   `--since 2026-12-05`, `--source ui`. Send Priya the CSV (it opens correctly in Excel).
2. **Over the network, for Priya herself:** set a secret before starting the server (in `run_local.bat`, a long random text, never share it in chat):
   `set FEEDBACK_ADMIN_TOKEN=<your secret>`. Then she can download with
   `curl -H "X-Admin-Token: <secret>" "https://<address>/feedback/export?format=csv" -o feedback.csv` (also `format=jsonl`, `&rating=-1`, `&since=...`)
   and see the counts at `/feedback/stats`. Without the token variable, both addresses are switched off (403). Posting a rating needs no token.
3. **Her framework can also write** to `POST /feedback` with `"source": "eval"`, if she wants her automatic judgements stored next to the human ones
   (then filter by `source`).

## What Priya can do with it
* **Human satisfaction:** thumbs-up rate per system / adapter run (e.g. base vs fine-tuned vs fine-tuned + RAG), excluding `route = small_talk`.
* **Error analysis:** read the thumbs-down rows by reason; the "made_up" ones are the hallucination cases for the write-up.
* **Judge vs human agreement:** join `normalized_question` with the golden dataset and her automatic scores, then compare (agreement rate / Cohen's kappa).
  This only works for rows where the tester asked a golden question.
* **New test cases:** frequent thumbs-down questions are candidates for the NEXT golden/dev set. Do not train on golden-set questions (leakage).

## Limits to state in the report
Testers choose whether to vote, the sample is small, one person's thumb is an opinion and not ground truth, and the page cannot verify who posted
what (anyone with the link can post). Use the numbers as a signal next to the golden-dataset metrics, not instead of them.

## Backup and reset
Stop the server and copy `data\feedback\feedback.db` (or just keep the CSV exports). To start clean, stop the server and delete that file; it is
created again on the next start.
