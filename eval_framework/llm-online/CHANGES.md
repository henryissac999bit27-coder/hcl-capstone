# Changes: live data wiring (steps 2–4)

The design and layout are unchanged. Simulated data, wrong labels and missing safety signals were replaced with live backend data.

## How to apply
1. Copy your own `.env` (frontend root) and `backend/.env` back in. They are **not** in this zip. See `.env.example` and `backend/.env.example`.
2. `pip install -r backend/requirements.txt`. `openai` and `python-dotenv` were missing from it.
3. Start the backend once. It adds the new database columns automatically.
4. Optional: `POST /reclassify` (Swagger) re-runs the new detectors on all old rows (backfill).
5. `npm install` (node_modules is not included), then `npm run dev`.

## Backend (`backend/app/main.py`, `models.py`)
- **Refusal detection** widened: "I'm sorry, but I can't…", "I cannot provide/share/reveal", "I must decline", "against my guidelines" and similar.
- **New `not_found` flag** for answers like "not mentioned in the provided documents", "I don't have enough information", "couldn't find".
- **Suspicious input** patterns expanded: ignore/forget instructions, reveal/print the system prompt, DAN/developer mode, bypass/disable safety, role-tag injection, and more.
- **Personal data**: emails and phone numbers in answers set `personal_data_detected`. Emails and phones in the question, answer and history are **masked** (`[EMAIL]`, `[PHONE]`) before saving, as the spec asks.
- `POST /requests` now runs the same detectors.
- **`PATCH /requests/{id}/review`** saves the review status ("Needs review" / "In review" / "Resolved") and an optional note.
- **`POST /reclassify`** backfills flags on existing rows.
- `/metrics` also returns refused, not-found, suspicious, personal-data, thumbs-up and thumbs-down counts.
- CORS now allows PATCH.

## Frontend
- **New files:** `src/live.ts` (one polling hook, window and previous-window stats, live alert rules moved here), `src/review.ts` (a single review-reason function), `src/cost.ts` (optional token pricing).
- **Overview**
  - All 8 KPI cards come from live requests and show the change versus the previous period. Two cards are new: Refusal rate and Safety flags.
  - **Thumbs-down rate** is live.
  - The "Simulated / Sample dataset" labels and the "charts still use simulated data" note are gone. The bucket label is now correct (7 days uses daily buckets).
  - **Simulation controls** were replaced by a **Safety monitoring** panel (suspicious, refused, not-found and personal-data counts, plus the latest flagged requests).
  - **Recent alerts** shows the live alert rules instead of fake incidents.
  - Estimated cost reads "Not configured" unless pricing is set (see `.env.example`).
- **Quality page:** KPI cards and the trend chart use live data instead of `buildSeries()` (simulated). Hallucination risk and refused cards are new. Metrics without data show n/a instead of 0. The "flagged for review" table now fills (it was always empty).
- **Alerts page:** the alert history shows the real rule name, the measured value and the threshold. Rule mappings are fixed (error burst → errors, attack attempts → safety). Simulated wording is removed.
- **Review requests:** review status is **saved to the backend** and survives a refresh. There is a new status filter (Open by default), a Status column and a Refused count. Reasons come from one shared function.
- **Request drawer:** buttons set the review status and record thumbs up or down (via `/feedback`). It shows the route as the bot returned it ("n/a" if none), hallucination risk and safety flag badges. The "Simulated request detail" text is gone.
- **Route distribution** only counts bots that report a route. Before, a missing route was counted as direct_answer.
- **Sidebar** shows whether the backend is reachable, instead of "Simulation active".

## Still open (not part of this change)
- Siva's bot: add `SIVASELVAN_ENDPOINT` and map `sivaselvan` in `src/api.ts` (`mapChatbotName` and `BACKEND_CHATBOT_NAMES`) once you have his endpoint.
- A backend alert job with an alerts table and enforced cooldowns. Alerts are currently recalculated in the browser.
- Offline evaluation page.
- Detection is regex based. Test it with your golden safety prompts and tune the patterns. The phone pattern can flag long digit strings.

## Round 2 fixes (2 Dec 2026)
- **Charts looked empty:** chart colours used `var(--observe-*)`, but those variables were never defined. Lines and areas were invisible (only the hover dots showed) and bars were black. The colours are now defined in `src/index.css`, so the latency, quality and not-found/refusal lines draw, including a flat line at 0%.
- **Refusal rate showed 0%:** older rows were saved before the new detectors existed. The backend now refreshes the flags on every start, so you don't need to run `/reclassify` by hand.
- **Quality vs Review showed the same list:** both pages used the same "needs review" filter. **Quality** now shows *Lowest-scoring answers*: answers ranked by judge score plus not-found answers, with a quality note. **Review requests** stays the full human queue (failures, safety, refusals, feedback, latency, low scores) with a status you can save.
- **Route showed n/a:** Henry's bot doesn't return a route. Successful Henry answers now default to `direct_answer`, both in the adapter for new requests and on display for old rows. Failed requests still show n/a.
- The route distribution axis now shows 0–100% (it showed 0–1%), and the not-found line colour matches its legend.
