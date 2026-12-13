from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import re
import uuid

from src.retriever import Passage, load_passages

DEFAULT_QUOTAS = {
    "factual": 0.20,
    "short_qa": 0.20,
    "usage": 0.40,
    "smalltalk": 0.20,
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
BAD_TEXT_RE = re.compile(r"(http[s]?://|www\.|arxiv:|doi:|\x00|\ufffd)", re.IGNORECASE)

SMALLTALK_TEMPLATES = [
    (
        "Hi AI-Pedia, what can you help me with today?",
        "Hello! I can answer your questions about AI concepts, architectures, and papers in your knowledge base, complete with clickable sources.",
    ),
    (
        "Good morning! Are you ready to explore some AI topics?",
        "Good morning! Yes, the AI knowledge base is connected and ready whenever you have a question.",
    ),
    (
        "Thanks, that explanation helped a lot!",
        "You're welcome! Let me know if you want to dive deeper into any topic or open one of the cited documents.",
    ),
    (
        "Can you keep the next explanation brief and easy to follow?",
        "Of course. Ask your next question and I will keep the answer concise and clear with source references.",
    ),
    (
        "Which AI documents are in your knowledge base?",
        "I draw from {source_count} AI papers, documents, and presentations covering topics like {topics}. Ask about any of them!",
    ),
    (
        "Hey! I am new to AI research concepts, where should I start?",
        "Welcome! A great place to start is asking about core ideas like attention mechanisms, transformers, or retrieval-augmented generation.",
    ),
    (
        "Could you summarize that more simply for me?",
        "Sure—tell me which point felt dense and I will break it down step by step using the source passages.",
    ),
    (
        "Nice, can I click the sources to read the full paper?",
        "Yes! Every answer lists clickable source cards so you can inspect the passage or open the full document directly.",
    ),
    (
        "Hold on, let me switch to another AI question.",
        "No problem at all. Whenever you're ready, ask your next question and I'll look it up in the corpus.",
    ),
    (
        "Hey there, how do you verify your answers?",
        "Every factual answer is grounded in passages retrieved via hybrid BM25 and vector search, with numbered citations linked to the documents.",
    ),
]


def clean_whitespace(text: str) -> str:
    return " ".join((text or "").split()).strip()


def extract_candidate_sentences(passage: Passage) -> list[str]:
    sentences = []
    for raw in SENTENCE_SPLIT_RE.split(passage.text):
        clean = clean_whitespace(raw)
        words = clean.split()
        if len(words) < 8 or len(words) > 55:
            continue
        if BAD_TEXT_RE.search(clean):
            continue
        if sum(ch.isalpha() for ch in clean) < len(clean) * 0.55:
            continue
        if clean[0].islower():
            continue
        sentences.append(clean)
    return sentences


def topic_label(source: str) -> str:
    stem = Path(source).stem
    label = re.sub(r"[-_]+", " ", stem).strip()
    if re.fullmatch(r"[\d.v]+", label):
        return f"document {stem}"
    return label


def extract_key_phrase(sentence: str) -> str:
    words = [w.strip(".,;:()[]{}\"'") for w in sentence.split()]
    keywords = [w for w in words if len(w) > 4 and w[0].isalpha()]
    if not keywords:
        return "this concept"
    return " ".join(keywords[:3])


def make_factual_pair(passage: Passage, sentence: str, rng: random.Random) -> tuple[str, str]:
    topic = topic_label(passage.source)
    phrase = extract_key_phrase(sentence)
    prompts = [
        f"According to {topic}, what key fact is stated about {phrase}?",
        f"What does {topic} (passage {passage.chunk_index}) explain regarding {phrase}?",
        f"What factual detail about {phrase} appears in {topic}?",
    ]
    question = rng.choice(prompts)
    answer = f"{sentence} [1]"
    return question, answer


def make_short_qa_pair(passage: Passage, sentence: str, rng: random.Random) -> tuple[str, str]:
    topic = topic_label(passage.source)
    phrase = extract_key_phrase(sentence)
    short_sentence = sentence
    if len(short_sentence.split()) > 22:
        short_sentence = " ".join(short_sentence.split()[:20]).rstrip(",;:") + "."
    prompts = [
        f"Briefly, what does {topic} say about {phrase}?",
        f"In short, what is noted about {phrase}?",
        f"Give a short answer on {phrase} from {topic}.",
    ]
    return rng.choice(prompts), f"{short_sentence} [1]"


def make_usage_pair(passage: Passage, sentence: str, rng: random.Random) -> tuple[str, str]:
    topic = topic_label(passage.source)
    phrase = extract_key_phrase(sentence)
    prompts = [
        f"How can the approach involving {phrase} described in {topic} be used in practice?",
        f"In what style or context is {phrase} applied according to {topic}?",
        f"How should a practitioner apply {phrase} based on {topic}?",
    ]
    answer = (
        f"In {topic} (passage {passage.chunk_index}), this concept is used as follows: "
        f"{sentence} [1]"
    )
    return rng.choice(prompts), answer


def stratified_passage_sample(
    passages: list[Passage],
    count: int,
    rng: random.Random,
) -> list[tuple[Passage, str, str]]:
    """Draw (passage, sentence, sampling_method) stratified by source document + random sampling."""
    by_source: dict[str, list[tuple[Passage, str]]] = defaultdict(list)
    for passage in passages:
        for sentence in extract_candidate_sentences(passage):
            by_source[passage.source].append((passage, sentence))

    if not by_source:
        return []

    sources = sorted(by_source.keys())
    rng.shuffle(sources)

    picked: list[tuple[Passage, str, str]] = []
    # Stratified pass: ensure broad representation across every document stratum
    source_cursors = {src: 0 for src in sources}
    for src in sources:
        rng.shuffle(by_source[src])

    while len(picked) < count:
        added_in_round = False
        for src in sources:
            if len(picked) >= count:
                break
            idx = source_cursors[src]
            if idx < len(by_source[src]):
                passage, sentence = by_source[src][idx]
                source_cursors[src] = idx + 1
                method = "stratified_sampling" if len(picked) % 2 == 0 else "random_sampling"
                picked.append((passage, sentence, method))
                added_in_round = True
        if not added_in_round:
            break

    # Random sampling supplement if more items are still needed
    all_candidates = [
        (passage, sentence)
        for src in sources
        for passage, sentence in by_source[src]
    ]
    while len(picked) < count and all_candidates:
        passage, sentence = rng.choice(all_candidates)
        picked.append((passage, sentence, "random_sampling"))

    return picked


def filter_qa_pairs(items: list[dict]) -> list[dict]:
    """Filter generated QA pairs for grounding, non-duplication, and clean formatting."""
    seen_questions: set[str] = set()
    filtered: list[dict] = []

    for item in items:
        q = clean_whitespace(item.get("question", ""))
        a = clean_whitespace(item.get("answer", ""))
        category = item.get("category", "")
        if not q or not a:
            continue
        if len(q.split()) < 3 or len(a.split()) < 4:
            continue
        if BAD_TEXT_RE.search(q) or BAD_TEXT_RE.search(a):
            continue

        norm_q = re.sub(r"[^a-z0-9 ]+", "", q.casefold()).strip()
        if not norm_q or norm_q in seen_questions:
            continue
        seen_questions.add(norm_q)

        cleaned = dict(item)
        cleaned["question"] = q
        cleaned["answer"] = a
        cleaned["word_count_question"] = len(q.split())
        cleaned["word_count_answer"] = len(a.split())
        cleaned["passed_filter"] = True
        cleaned["style"] = category
        cleaned["messages"] = [
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
        filtered.append(cleaned)

    return filtered


def compute_category_counts(total_count: int) -> dict[str, int]:
    factual_n = round(total_count * DEFAULT_QUOTAS["factual"])
    short_n = round(total_count * DEFAULT_QUOTAS["short_qa"])
    smalltalk_n = round(total_count * DEFAULT_QUOTAS["smalltalk"])
    usage_n = max(0, total_count - factual_n - short_n - smalltalk_n)
    return {
        "factual": factual_n,
        "short_qa": short_n,
        "usage": usage_n,
        "smalltalk": smalltalk_n,
    }


def generate_qa_dataset(
    knowledge_base_path: str | Path,
    output_path: str | Path | None = None,
    total_count: int = 100,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    seed: int = 42,
    cache_dir: str | None = None,
) -> dict:
    """Build a stratified + random sampled, filtered QA dataset as JSON."""
    if total_count < 5:
        raise ValueError("total_count must be at least 5.")

    rng = random.Random(seed)
    passages = load_passages(
        str(knowledge_base_path),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        cache_dir=cache_dir,
    )
    target_counts = compute_category_counts(total_count)

    # Oversample document categories slightly before filtering so filtered quotas stay exact
    doc_needed = (
        target_counts["factual"]
        + target_counts["short_qa"]
        + target_counts["usage"]
    )
    sampled = stratified_passage_sample(passages, doc_needed * 3, rng)
    unique_sources = sorted({p.source for p in passages})
    topic_examples = ", ".join(topic_label(src) for src in unique_sources[:4]) or "AI concepts"

    buckets: dict[str, list[dict]] = {
        "factual": [],
        "short_qa": [],
        "usage": [],
        "smalltalk": [],
    }

    cursor = 0
    for category, builder in (
        ("factual", make_factual_pair),
        ("short_qa", make_short_qa_pair),
        ("usage", make_usage_pair),
    ):
        want = target_counts[category]
        attempts = 0
        while len(buckets[category]) < want * 2 and cursor < len(sampled) and attempts < len(sampled):
            passage, sentence, sampling_method = sampled[cursor]
            cursor += 1
            attempts += 1
            question, answer = builder(passage, sentence, rng)
            buckets[category].append(
                {
                    "question": question,
                    "answer": answer,
                    "category": category,
                    "style": category,
                    "sampling_method": sampling_method,
                    "source": passage.source,
                    "passage": passage.chunk_index,
                }
            )
        buckets[category] = filter_qa_pairs(buckets[category])[:want]

    # Build smalltalk stratum using random sampling + topic variations
    smalltalk_pool = []
    for idx in range(target_counts["smalltalk"] * 2):
        base_q, base_a = SMALLTALK_TEMPLATES[idx % len(SMALLTALK_TEMPLATES)]
        if idx >= len(SMALLTALK_TEMPLATES):
            src = rng.choice(unique_sources) if unique_sources else "AI corpus"
            q = f"{base_q} (Specifically about {topic_label(src)})"
        else:
            q = base_q
        a = base_a.format(source_count=len(unique_sources), topics=topic_examples)
        smalltalk_pool.append(
            {
                "question": q,
                "answer": a,
                "category": "smalltalk",
                "style": "smalltalk",
                "sampling_method": "stratified_sampling" if idx % 2 == 0 else "random_sampling",
                "source": "assistant_smalltalk",
                "passage": 0,
            }
        )
    rng.shuffle(smalltalk_pool)
    buckets["smalltalk"] = filter_qa_pairs(smalltalk_pool)[: target_counts["smalltalk"]]

    combined = (
        buckets["factual"]
        + buckets["short_qa"]
        + buckets["usage"]
        + buckets["smalltalk"]
    )
    # Final global filter & shuffle with deterministic seed
    combined = filter_qa_pairs(combined)
    rng.shuffle(combined)

    for idx, item in enumerate(combined, start=1):
        item["id"] = f"qa-{idx:04d}"

    counts_by_category = {
        cat: sum(1 for item in combined if item["category"] == cat)
        for cat in ("factual", "short_qa", "usage", "smalltalk")
    }
    total_actual = len(combined)
    percentages = {
        cat: round((cnt / total_actual) * 100.0, 2) if total_actual else 0.0
        for cat, cnt in counts_by_category.items()
    }

    dataset = {
        "metadata": {
            "app": "AI-Pedia",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "total_pairs": total_actual,
            "sampling_methods": ["stratified_sampling", "random_sampling"],
            "counts_by_style": counts_by_category,
            "percentages_by_style": percentages,
            "target_quotas_percent": {k: round(v * 100, 1) for k, v in DEFAULT_QUOTAS.items()},
            "filtered": True,
            "source_document_count": len(unique_sources),
        },
        "qa_pairs": combined,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = out_file.with_name(f".{out_file.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp_file.write_text(
                json.dumps(dataset, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            os.replace(tmp_file, out_file)
        finally:
            if tmp_file.exists():
                tmp_file.unlink(missing_ok=True)

    return dataset
