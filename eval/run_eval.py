"""
Evaluation harness: measures retrieval and answers on eval/questions.jsonl
over the documents in eval/sample_kb (or your own, with --kb-files / --questions).

Commands (run from the project root):

  python -m eval.run_eval baseline
      The original app's pipeline: MiniLM embeddings, plain 1000-char
      chunks, vector search only, top 3.

  python -m eval.run_eval retrieval --embedding microsoft/harrier-oss-v1-0.6b [--contextual]
      The new pipeline with one embedding model, in three variants:
      vector only / + keyword search (hybrid) / + reranker.

  python -m eval.run_eval answers [--baseline]
      End-to-end answers from the LLM, checked for required facts,
      citations, language and refusing when the answer isn't in the KB.

  python -m eval.run_eval report
      Collects all results into eval/results.md.

Retrieval counts as a hit when a returned chunk comes from the expected
document and contains one of the question's `relevant_text` strings.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.config import Settings  # noqa: E402
from rag.llm import question_language  # noqa: E402
from rag.store import collection_name  # noqa: E402

EVAL_DIR = ROOT / "eval"
CACHE = EVAL_DIR / ".cache"
RESULTS = EVAL_DIR / "results"


def load_questions(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def is_relevant(question, filename, text):
    return filename == question["expected_doc"] and any(t in text for t in question["relevant_text"])


def retrieval_metrics(questions, ranked_lists):
    """ranked_lists[i]: list of (filename, text) in rank order for questions[i]."""
    hits = {1: [], 3: [], 5: []}
    reciprocal_ranks = []
    per_question = []
    for q, ranked in zip(questions, ranked_lists):
        rank = next((i + 1 for i, (f, t) in enumerate(ranked) if is_relevant(q, f, t)), None)
        for k in hits:
            hits[k].append(rank is not None and rank <= k)
        reciprocal_ranks.append(1 / rank if rank else 0.0)
        per_question.append({"id": q["id"], "type": q["type"], "rank": rank})
    return {
        "hit@1": float(np.mean(hits[1])),
        "hit@3": float(np.mean(hits[3])),
        "hit@5": float(np.mean(hits[5])),
        "mrr": float(np.mean(reciprocal_ranks)),
        "per_question": per_question,
    }


def save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved eval/results/{name}.json")


def search_queries(questions, settings):
    """
    For each question, what the app searches: [question (rewritten if it is
    a follow-up), its translation to the other language]. LLM output is cached.
    """
    from rag.llm import make_llm, rewrite_question, translate_query

    cache_path = CACHE / "queries.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    llm = None
    queries = []
    for q in questions:
        key = f"{settings.llm_model}|{q['id']}"
        if key not in cache:
            llm = llm or make_llm(settings, temperature=0)
            rewritten = rewrite_question(llm, q.get("history", []), q["question"])
            cache[key] = [rewritten, translate_query(llm, rewritten)]
            print(f"  {q['id']}: {' | '.join(cache[key])}")
        queries.append(cache[key])
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    if llm is not None:
        unload_local_llm(settings)
    return queries


def unload_local_llm(settings):
    """Free the local Ollama model's memory before loading the embedding model and reranker."""
    if "localhost:11434" in settings.llm_base_url or "127.0.0.1:11434" in settings.llm_base_url:
        import subprocess

        subprocess.run(["ollama", "stop", settings.llm_model], capture_output=True)


def kb_files(args):
    folder = Path(args.kb_files)
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.name.startswith("."))


# ---------------------------------------------------------------- baseline


def run_baseline(args):
    """The original app: MiniLM, RecursiveCharacterTextSplitter(1000, 200), cosine top 3, no rewrite."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from sentence_transformers import SentenceTransformer

    from rag.loaders import PAGE_MARKER, load_file

    questions = [q for q in load_questions(args.questions) if q["expected_doc"]]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for path in kb_files(args):
        text = "\n".join(l for l in load_file(path).markdown.splitlines() if not PAGE_MARKER.match(l))
        chunks += [(path.name, c) for c in splitter.split_text(text)]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    doc_vectors = model.encode([c for _, c in chunks], normalize_embeddings=True)
    query_vectors = model.encode([q["question"] for q in questions], normalize_embeddings=True)
    ranked = [[chunks[i] for i in np.argsort(-(doc_vectors @ qv))[:3]] for qv in query_vectors]

    result = {"name": "Baseline (original app)", "chunks": len(chunks),
              "variants": {"MiniLM, vector, top 3": retrieval_metrics(questions, ranked)}}
    save("retrieval-baseline", result)
    print_metrics(result)


# ---------------------------------------------------------------- new pipeline


def build_kb(settings, files, contextual):
    from rag.llm import make_llm
    from rag.models import Embedder
    from rag.store import KnowledgeBase

    embedder = Embedder(settings.embedding_model, settings.query_instruction, settings.device)
    kb = KnowledgeBase(settings, embedder)
    llm = make_llm(settings, temperature=0) if contextual else None
    started = time.time()
    for path in files:
        _, new = kb.add_file(path, path.name, llm=llm)
        if new:
            print(f"  indexed {path.name}")
    print(f"  {kb.chunk_count()} chunks ({time.time() - started:.0f}s)")
    return kb, embedder


def run_retrieval(args):
    from rag.models import Reranker
    from rag.retrieval import Retriever

    contextual = args.contextual
    name = collection_name(args.embedding).removeprefix("kb-") + ("-contextual" if contextual else "")
    rerank_note = " (+ reranker variant)" if args.rerank else ""
    settings = Settings().with_overrides(
        embedding_model=args.embedding,
        kb_dir=str(CACHE / name),
        contextual_chunks=contextual,
    )
    questions = [q for q in load_questions(args.questions) if q["expected_doc"]]
    queries = search_queries(questions, settings)
    kb, embedder = build_kb(settings, kb_files(args), contextual)

    # (settings, reranker, use the translated query too)
    variants = {
        "vector only": (settings.with_overrides(hybrid_search=False), None, False),
        "vector + bilingual query": (settings.with_overrides(hybrid_search=False), None, True),
        f"hybrid (BM25 weight {settings.bm25_weight}) + bilingual": (settings, None, True),
    }
    if args.rerank:
        reranker = Reranker(settings.reranker_model, settings.rerank_instruction, settings.device)
        variants[f"hybrid + bilingual + reranker ({settings.reranker_model.split('/')[-1]})"] = (
            settings, reranker, True)
    print(f"  measuring {len(variants)} variants{rerank_note}")
    result = {"name": f"{args.embedding}" + (" + contextual chunks" if contextual else ""),
              "chunks": kb.chunk_count(), "variants": {}}
    for label, (variant_settings, variant_reranker, bilingual) in variants.items():
        retriever = Retriever(kb, embedder, variant_reranker, variant_settings)
        started = time.time()
        ranked = [[(p.filename, p.text) for p in retriever.search(qs if bilingual else qs[:1])]
                  for qs in queries]
        metrics = retrieval_metrics(questions, ranked)
        metrics["seconds_per_query"] = (time.time() - started) / len(queries)
        result["variants"][label] = metrics
    save(f"retrieval-{name}", result)
    print_metrics(result)


# ---------------------------------------------------------------- answers


def check_answer(question, answer):
    text = answer.lower()
    groups = question["must_include"]
    satisfied = [any(alt.lower() in text for alt in group) for group in groups]
    answerable = question["expected_doc"] is not None
    # Same word-based rule as the app; commands in `code` don't count toward the language.
    prose = re.sub(r"`[^`]*`", " ", answer)
    return {
        "facts": sum(satisfied) / len(groups),
        "all_facts": all(satisfied),
        "cited": bool(re.search(r"\[\d+\]", answer)) if answerable else None,
        "right_language": question_language(prose) == question_language(question["question"]),
    }


def summarize_answers(per_question):
    answerable = [r for r in per_question if r["type"] != "unanswerable"]
    unanswerable = [r for r in per_question if r["type"] == "unanswerable"]
    return {
        "answerable_all_facts": float(np.mean([r["all_facts"] for r in answerable])),
        "answerable_fact_score": float(np.mean([r["facts"] for r in answerable])),
        "cited": float(np.mean([bool(r["cited"]) for r in answerable])),
        "unanswerable_refused": float(np.mean([r["all_facts"] for r in unanswerable])) if unanswerable else None,
        "right_language": float(np.mean([r["right_language"] for r in per_question])),
        "seconds_per_answer": float(np.mean([r["seconds"] for r in per_question])),
    }


def run_answers(args):
    questions = load_questions(args.questions)
    if args.baseline:
        name, answer_fn = "answers-baseline", baseline_answerer(args)
    else:
        name, answer_fn = args.name or "answers-new", new_answerer(args)

    per_question = []
    for q in questions:
        started = time.time()
        answer = answer_fn(q)
        seconds = time.time() - started
        checks = check_answer(q, answer)
        per_question.append({"id": q["id"], "type": q["type"], "seconds": seconds, "answer": answer, **checks})
        print(f"  {q['id']:<18} facts={checks['facts']:.2f} cited={checks['cited']} "
              f"lang={checks['right_language']} ({seconds:.1f}s)")
    result = {"name": name, "summary": summarize_answers(per_question), "per_question": per_question}
    save(name, result)
    print(json.dumps(result["summary"], indent=2))


def run_rescore(args):
    """Re-check saved answers (after changing the checks) without calling the LLM again."""
    questions = {q["id"]: q for q in load_questions(args.questions)}
    for path in sorted(RESULTS.glob("answers-*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        for row in result["per_question"]:
            row.update(check_answer(questions[row["id"]], row["answer"]))
        timing_valid = result.get("summary", {}).get("seconds_per_answer") is not None
        result["summary"] = summarize_answers(result["per_question"])
        if not timing_valid:
            result["summary"]["seconds_per_answer"] = None
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(path.name, json.dumps(result["summary"]))


def new_answerer(args):
    from rag.pipeline import Assistant

    settings = Settings().with_overrides(kb_dir=str(CACHE / collection_name(Settings().embedding_model).removeprefix("kb-")))
    assistant = Assistant(settings)
    for path in kb_files(args):
        assistant.add_file(path, path.name)

    def answer(q):
        result = assistant.ask(q["question"], q.get("history", []))
        return "".join(result.stream)

    return answer


def baseline_answerer(args):
    """The original app end to end: MiniLM top 3, its prompt, llama3 (no conversation memory)."""
    from langchain_core.prompts import PromptTemplate
    from langchain_openai import ChatOpenAI
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from sentence_transformers import SentenceTransformer

    from rag.loaders import PAGE_MARKER, load_file

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = []
    for path in kb_files(args):
        text = "\n".join(l for l in load_file(path).markdown.splitlines() if not PAGE_MARKER.match(l))
        chunks += splitter.split_text(text)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    doc_vectors = model.encode(chunks, normalize_embeddings=True)
    prompt = PromptTemplate.from_template(
        "You are a helpful assistant for question-answering tasks.\n"
        "Use ONLY the following pieces of retrieved context to answer the question.\n"
        "If the answer is not found in the context, you MUST respond exactly with:\n"
        '"I cannot answer this based on the provided document."\n\n'
        "Do NOT use any prior knowledge. Do NOT make up information.\n"
        "Be concise and direct in your answer.\n\nContext:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    llm = ChatOpenAI(base_url=Settings().llm_base_url, api_key="ollama", model=args.baseline_model, temperature=0)

    def answer(q):
        qv = model.encode([q["question"]], normalize_embeddings=True)[0]
        context = "\n\n---\n\n".join(chunks[i] for i in np.argsort(-(doc_vectors @ qv))[:3])
        return llm.invoke(prompt.format(context=context, question=q["question"])).content

    return answer


# ---------------------------------------------------------------- report


def print_metrics(result):
    print(f"\n{result['name']}  ({result['chunks']} chunks)")
    for label, m in result["variants"].items():
        print(f"  {label:<26} hit@1={m['hit@1']:.2f}  hit@3={m['hit@3']:.2f}  hit@5={m['hit@5']:.2f}  MRR={m['mrr']:.2f}")


def run_report(args):
    lines = ["# Evaluation results", "",
             f"Questions: `{args.questions}`, documents: `{args.kb_files}`.", "",
             "## Retrieval", "",
             "| Configuration | Hit@1 | Hit@3 | Hit@5 | MRR | sec/query |",
             "|---|---|---|---|---|---|"]
    for path in sorted(RESULTS.glob("retrieval-*.json"), key=lambda p: (p.name != "retrieval-baseline.json", p.name)):
        result = json.loads(path.read_text(encoding="utf-8"))
        for label, m in result["variants"].items():
            seconds = f"{m['seconds_per_query']:.2f}" if "seconds_per_query" in m else "–"
            lines.append(f"| {result['name']} — {label} | {m['hit@1']:.2f} | {m['hit@3']:.2f} | "
                         f"{m['hit@5']:.2f} | {m['mrr']:.2f} | {seconds} |")

    labels = {
        "answers-baseline.json": "Original app (MiniLM top 3 + llama3)",
        "answers-new-before-prompt-fix.json": "New pipeline, first prompt",
        "answers-new.json": "New pipeline",
        "answers-images-neighbors.json": "+ images & Confluence, with NEIGHBOR_CHUNKS=1 (39 questions)",
        "answers-images.json": "+ images & Confluence, final defaults (39 questions)",
    }
    answer_files = [RESULTS / name for name in labels if (RESULTS / name).exists()]
    if answer_files:
        lines += ["", "## Answers", "",
                  "| Pipeline | All required facts | Fact score | Cites sources | Says \"not found\" when it should | Right language | sec/answer |",
                  "|---|---|---|---|---|---|---|"]
        for path in answer_files:
            s = json.loads(path.read_text(encoding="utf-8"))["summary"]
            refused = f"{s['unanswerable_refused']:.2f}" if s["unanswerable_refused"] is not None else "–"
            label = labels[path.name]
            seconds = f"{s['seconds_per_answer']:.1f}" if s.get("seconds_per_answer") else "–"
            lines.append(f"| {label} | {s['answerable_all_facts']:.2f} | {s['answerable_fact_score']:.2f} | "
                         f"{s['cited']:.2f} | {refused} | {s['right_language']:.2f} | {seconds} |")

    out = EVAL_DIR / "results.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {out.relative_to(ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["baseline", "retrieval", "answers", "rescore", "report"])
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--kb-files", default="eval/sample_kb")
    parser.add_argument("--embedding", default=Settings().embedding_model)
    parser.add_argument("--contextual", action="store_true", help="add LLM-written context to each chunk")
    parser.add_argument("--rerank", action="store_true", help="retrieval: also measure with the reranker")
    parser.add_argument("--baseline", action="store_true", help="answers: run the original app instead")
    parser.add_argument("--name", help="answers: save the results under this name (default answers-new)")
    parser.add_argument("--baseline-model", default="llama3", help="LLM for the baseline answers")
    args = parser.parse_args()
    commands = {"baseline": run_baseline, "retrieval": run_retrieval, "answers": run_answers,
                "rescore": run_rescore, "report": run_report}
    commands[args.command](args)


if __name__ == "__main__":
    main()
