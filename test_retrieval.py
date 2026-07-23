"""
Retrieval validation script.

Runs a fixed set of sanity-check queries against the Chroma vector store
and confirms the top result's category matches expectations. Uses the same
ONNX Runtime embedding singleton as the rest of the application (instead of
the previous PyTorch-based `HuggingFaceEmbeddings`) so validation reflects
the exact embedding space used in production.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_chroma import Chroma

from embeddings import get_embeddings

load_dotenv()

logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("kiitmate.test_retrieval")

QUERIES: List[Tuple[str, str]] = [
    ("What is the fee for CSE B.Tech?", "fees"),
    ("What is the minimum attendance required?", "exams"),
    ("Who founded KIIT?", "university"),
    ("What is KIIT Quest?", "community"),
    ("When is the mid semester exam in 2025?", "calendar"),
    ("What is the tuition cost for computer engineering?", "fees"),
    ("What is the fee of btech cse?", "fees"),
    ("what are the technical socities at kiit", "campus"),
    ("what are the tech domains at kiit nexus", "community"),
    ("What are the hostel fees?", "fees"),
]


def main() -> None:
    embeddings = get_embeddings()
    db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    print("=== Retrieval Validation ===\n")
    all_passed = True

    for question, expected_category in QUERIES:
        results = db.similarity_search(question, k=2)
        top_category = results[0].metadata.get("category", "unknown")
        passed = "✅" if expected_category in top_category else "❌"
        if "❌" in passed:
            all_passed = False
        print(f"{passed} Q: {question}")
        print(f"   Expected: [{expected_category}] | Got: [{top_category}]")
        print(f"   → {results[0].page_content[:100]}...\n")

    if all_passed:
        print("🎉 All checks passed! Move to Phase 3.")
    else:
        print("⚠️  Some checks failed. Fix the relevant .txt files and re-run ingest.py")


if __name__ == "__main__":
    main()
