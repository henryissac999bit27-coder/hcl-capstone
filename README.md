# HCL Capstone: fine-tuning versus RAG

One question: **from the same 20 documents and the same small model (Phi-4-mini), does fine-tuning or RAG give better answers?**
Three projects answer it, and one evaluation framework compares them.

| Folder | Owner | What it is | README |
|---|---|---|---|
| `fine_tuning/` | Henry Issac | Project A: Phi-4-mini fine-tuned with QLoRA, FastAPI back end, React chat app with accounts | [fine_tuning/README.md](fine_tuning/README.md) |
| `agentic_rag/` | Sivaselvan | Project B: document parser, retriever and agentic RAG | `agentic_rag/README.md` (Siva adds it) |
| `eval_framework/`, `golden/` | Priya | Golden dataset, evaluation framework, judge model | `eval_framework/README.md` (Priya adds it) |
| `common/` | shared | SLM client, common answer format (`POST /ask`), pinned model settings | |
| `DECISIONS.md` | shared | Every team decision with date, owner and reason | |

All three systems answer through the same interface: `POST /ask {question, history}` returns `{answer, contexts, route, latency_s, tokens, trace}`,
so the evaluation framework can call each of them the same way (`common/interface.py`).

## Repository layout

```
common/            shared code (change only after talking to the others)
corpus/            the 20 source documents (added by the team, see DECISIONS #3)
fine_tuning/       Henry
agentic_rag/       Sivaselvan
eval_framework/    Priya
golden/            Priya
DECISIONS.md   .env.example   .gitignore   requirements.txt   requirements-train.txt
```

## Setup (everyone)

```
git clone https://github.com/henryissac999bit27-coder/hcl-capstone.git
cd hcl-capstone
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          then paste your own keys into .env (never commit it)
```
Then follow the README of your own folder.

## How to push your work

Each person works on their own branch and only edits their own folder.

```
git checkout -b siva                  (Priya: priya, Henry: henry)
   ... copy or edit your files inside your folder ...
git status                            check: no .env, no keys, no venv, no files over 50 MB
git add .
git commit -m "Add agentic RAG parser"
git push -u origin siva
```
Then open the repository on GitHub, click **Compare & pull request**, and merge into `main` (the mentor or Henry reviews).
Before the next piece of work: `git checkout main`, `git pull`, `git checkout siva`, `git merge main`.

## Rules

1. Only edit your own folder. `common/` and `DECISIONS.md` change only after the three of us agree.
2. Never commit `.env`, keys, passwords, databases, `venv`, model weights or files over 50 MB (use a link in your README).
   If a key was ever committed, create a new key in the provider's portal, because git keeps old files.
3. Each folder has its own README: what it is, how to run it, what each file does, results and known limits.
4. Fill in `DECISIONS.md` for every decision (model, corpus, judge model, settings).
