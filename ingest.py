"""
Bulk-load a folder of documents into the knowledge base.

    python ingest.py path/to/folder [--reindex]
    python ingest.py --confluence [SPACE_OR_PAGE_URL ...]

Supported files: PDF, Word (.docx), HTML, Markdown, text and images.
Sub-folders are included. Files already in the knowledge base are skipped.
--reindex also indexes documents the current embedding model hasn't indexed
yet (after changing EMBEDDING_MODEL).
--confluence syncs Confluence spaces / page trees (default: CONFLUENCE_SOURCES
from .env); run it on a schedule (cron) to keep the knowledge base current.
"""

import argparse
from pathlib import Path

from rag.config import load_settings
from rag.loaders import SUPPORTED_EXTENSIONS
from rag.pipeline import Assistant


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", nargs="?", help="folder with documents to add")
    parser.add_argument("--reindex", action="store_true", help="index documents missing for the current model")
    parser.add_argument("--confluence", nargs="*", metavar="SOURCE",
                        help="sync Confluence space keys / page URLs (default: CONFLUENCE_SOURCES)")
    args = parser.parse_args()

    assistant = Assistant(load_settings())
    if args.reindex:
        count = assistant.kb.reindex_missing(
            llm=assistant.precise_llm, progress=lambda message, fraction: print(message)
        )
        print(f"Re-indexed {count} documents.")

    if args.folder:
        files = sorted(
            p for p in Path(args.folder).rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and not p.name.startswith(".")
        )
        added = skipped = failed = 0
        for path in files:
            try:
                _, is_new = assistant.add_file(path, path.name)
                added += is_new
                skipped += not is_new
                print(f"{'added  ' if is_new else 'exists '} {path}")
            except Exception as error:
                failed += 1
                print(f"FAILED  {path}: {error}")
        print(f"\nAdded {added}, already present {skipped}, failed {failed}.")

    if args.confluence is not None:
        sources = args.confluence or assistant.settings.confluence_sources.split(",")
        result = assistant.sync_confluence(sources, progress=lambda message, fraction: print(message))
        print(f"\nConfluence: {result.summary()}")
        for title, error in result.failed:
            print(f"FAILED  {title}: {error}")

    print(f"Knowledge base: {len(assistant.kb.documents())} documents, {assistant.kb.chunk_count()} passages.")


if __name__ == "__main__":
    main()
