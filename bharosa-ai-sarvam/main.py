from __future__ import annotations

import argparse
import shlex
import sys

from bharosa.config import get_settings
from bharosa.documents import build_chunks, expand_input_paths, extract_pages
from bharosa.embeddings import LocalEmbedder
from bharosa.rag import RAGAssistant
from bharosa.sarvam_client import SarvamClient
from bharosa.vector_store import LanceVectorStore


def select_document_files() -> list[str]:
    """Open a native file picker for PDF/TXT/MD files, with a terminal fallback."""
    print("\n[upload] Select one or more PDF, TXT, or MD files in the file window.")
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
            selected = filedialog.askopenfilenames(
                parent=root,
                title="Choose documents for Bharosa AI",
                filetypes=[
                    ("Supported documents", "*.pdf *.txt *.md"),
                    ("PDF files", "*.pdf"),
                    ("Text files", "*.txt"),
                    ("Markdown files", "*.md"),
                    ("All files", "*.*"),
                ],
            )
        finally:
            root.destroy()
        return list(selected)
    except Exception as exc:
        print(f"[upload] Native file picker is unavailable: {exc}")
        try:
            raw_path = input("Enter one document path (or press Enter to skip): ").strip()
        except (EOFError, KeyboardInterrupt):
            return []
        if not raw_path:
            return []
        return [raw_path.strip('"').strip("'")]


def build_components(require_api_key: bool = True):
    settings = get_settings()
    if require_api_key and not settings.sarvam_api_key:
        raise RuntimeError(
            "SARVAM_API_KEY is not configured. Copy .env.example to .env and add your Sarvam API key."
        )

    embedder = LocalEmbedder(settings.embedding_model)
    store = LanceVectorStore(settings.database_dir)
    sarvam = None
    if require_api_key:
        sarvam = SarvamClient(
            api_key=settings.sarvam_api_key or "",
            model=settings.sarvam_model,
            max_tokens=settings.sarvam_max_tokens,
            reasoning_effort=settings.sarvam_reasoning_effort,
        )
    return settings, embedder, store, sarvam


def ingest_with_components(inputs: list[str], settings, embedder, store) -> int:
    paths = expand_input_paths(inputs)
    if not paths:
        raise RuntimeError("No PDF, TXT or MD files were found in the supplied path(s).")

    total_chunks = 0
    for path in paths:
        print(f"\n[ingest] Reading: {path}")
        pages = extract_pages(path)
        chunks = build_chunks(path, pages, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            print(f"[skip] No usable text found in {path.name}")
            continue
        print(f"[ingest] Creating {len(chunks)} chunk(s) and local embeddings...")
        vectors = embedder.encode_documents([chunk.text for chunk in chunks])
        store.upsert_chunks(chunks, vectors)
        total_chunks += len(chunks)
        print(f"[ok] Indexed {len(chunks)} chunk(s) from {path.name}")

    print(f"\n[complete] Indexed {total_chunks} chunk(s) from {len(paths)} file(s).")
    print(f"[database] {settings.database_dir}")
    return total_chunks


def ingest_paths(inputs: list[str]) -> int:
    settings, embedder, store, _ = build_components(require_api_key=False)
    return ingest_with_components(inputs, settings, embedder, store)


def print_sources(store: LanceVectorStore) -> None:
    sources = store.list_sources()
    if not sources:
        print("No documents have been indexed yet. Use :upload to choose a file, or :ingest <path>.")
        return
    print("\nIndexed documents:")
    for item in sources:
        print(f"  - {item['source_name']} | {item['size']} chunk(s)")
        print(f"    {item['source_path']}")


def print_answer(answer) -> None:
    print("\nBharosa AI:\n")
    print(answer.text)
    if answer.document_sources:
        print("\nDocument sources retrieved:")
        for line in answer.document_sources:
            print(f"  {line}")
    print()


def chat_loop() -> None:
    settings, embedder, store, sarvam = build_components(require_api_key=True)
    assert sarvam is not None
    assistant = RAGAssistant(
        embedder=embedder,
        store=store,
        sarvam=sarvam,
        top_k=settings.top_k,
        max_context_chars=settings.max_context_chars,
    )
    history: list[tuple[str, str]] = []

    print("\n====================================================")
    print("                 BHAROSA AI — SARVAM")
    print("====================================================")
    print(f"Model: {settings.sarvam_model}")
    print("RAG: local MiniLM embeddings + LanceDB")
    print("Generation: Sarvam AI Chat Completion API")
    print("External web search: not configured")
    print("Commands: :help  :upload  :sources  :ingest <path>  :clear  :exit")
    print("Ask a question about your indexed documents.\n")
    print_sources(store)

    try:
        while True:
            try:
                question = input("\nYou> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye.")
                break

            if not question:
                continue
            command = question.lower()
            if command in {":exit", ":quit", "exit", "quit"}:
                print("Goodbye.")
                break
            if command == ":help":
                print(
                    "\nCommands:\n"
                    "  :help             Show this help\n"
                    "  :upload           Open a file picker to add PDF/TXT/MD files\n"
                    "  :sources          List indexed files\n"
                    "  :ingest <path>    Index a PDF/TXT/MD file or a folder\n"
                    "  :clear            Clear conversation history (not documents)\n"
                    "  :exit             Exit Bharosa AI"
                )
                continue
            if command == ":upload":
                selected_files = select_document_files()
                if not selected_files:
                    print("[upload] No files selected. Your existing indexed documents are unchanged.")
                    continue
                try:
                    ingest_with_components(selected_files, settings, embedder, store)
                except Exception as exc:
                    print(f"[error] Could not ingest selected files: {exc}")
                continue
            if command == ":sources":
                print_sources(store)
                continue
            if command == ":clear":
                history.clear()
                print("Conversation history cleared. Indexed documents are unchanged.")
                continue
            if command.startswith(":ingest "):
                raw_path = question[len(":ingest ") :].strip()
                try:
                    parts = shlex.split(raw_path, posix=False)
                    parts = [
                        part[1:-1]
                        if len(part) >= 2 and part[0] == part[-1] and part[0] in {'"', "'"}
                        else part
                        for part in parts
                    ]
                    if not parts:
                        print("Usage: :ingest <file-or-folder>")
                        continue
                    ingest_with_components(parts, settings, embedder, store)
                except Exception as exc:
                    print(f"[error] Could not ingest: {exc}")
                continue

            try:
                print("[thinking] Retrieving context and generating with Sarvam AI...")
                answer, _retrieved = assistant.answer(question, history)
                print_answer(answer)
                history.append((question, answer.text))
                history = history[-4:]
            except Exception as exc:
                print(f"\n[error] {exc}")
                print("Check SARVAM_API_KEY, SARVAM_MODEL, internet connection and Sarvam account credits/rate limits.")
    finally:
        sarvam.close()


def interactive_start() -> None:
    """Start by letting the user choose documents, then open terminal chat."""
    print("\n====================================================")
    print("             BHAROSA AI — DOCUMENT UPLOAD")
    print("====================================================")
    selected_files = select_document_files()
    if selected_files:
        ingest_paths(selected_files)
    else:
        print("[upload] No new files selected. Continuing with previously indexed documents, if any.")
    chat_loop()


def clear_database() -> None:
    settings, _, store, _ = build_components(require_api_key=False)
    deleted = store.clear()
    print(f"Removed {deleted} chunk(s) from {settings.database_dir}.")


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Bharosa AI — terminal RAG assistant powered by Sarvam AI."
    )
    subparsers = parser.add_subparsers(dest="command")

    ingest_parser = subparsers.add_parser("ingest", help="Index PDF/TXT/MD files or folders")
    ingest_parser.add_argument("paths", nargs="+", help="File or folder path(s)")

    run_parser = subparsers.add_parser("run", help="Index file(s), then start terminal chat")
    run_parser.add_argument("paths", nargs="+", help="File or folder path(s)")

    subparsers.add_parser("chat", help="Start terminal chat with already indexed documents")
    subparsers.add_parser("sources", help="List indexed documents")
    subparsers.add_parser("clear", help="Delete all indexed document chunks")
    subparsers.add_parser("interactive", help="Choose documents with a file picker, then start chat")
    return parser


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    try:
        if args.command == "ingest":
            ingest_paths(args.paths)
        elif args.command == "run":
            ingest_paths(args.paths)
            chat_loop()
        elif args.command == "chat":
            chat_loop()
        elif args.command == "sources":
            _, _, store, _ = build_components(require_api_key=False)
            print_sources(store)
        elif args.command == "clear":
            clear_database()
        elif args.command == "interactive":
            interactive_start()
        else:
            interactive_start()
        return 0
    except Exception as exc:
        print(f"\n[error] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
