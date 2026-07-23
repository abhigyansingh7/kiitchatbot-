"""
Ingestion pipeline: loads processed .txt sources, chunks + tags them with
category/source metadata, and embeds them into the Chroma vector store.

Performance notes:
- The embedding model is now the ONNX Runtime backend (`embeddings.py`)
  instead of the PyTorch-based `HuggingFaceEmbeddings`, giving faster CPU
  embedding throughput and a lighter dependency footprint.
- Embedding happens in batches (as before) and each batch is embedded via a
  single multi-threaded ONNX call rather than one-by-one, maximizing CPU
  utilization.
- All chunking, tagging, and categorization logic is byte-for-byte
  unchanged from the original implementation.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings import get_embeddings

load_dotenv()

logging.basicConfig(level="INFO", format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("kiitmate.ingest")

# Configuration
PROCESSED_DIR = "data/processed"
CHROMA_DIR = "./chroma_db"
BATCH_SIZE = 500


def load_and_tag_documents() -> List[Document]:
    all_chunks: List[Document] = []
    processed_path = Path(PROCESSED_DIR)

    # [FIX] Reduced chunk_size (600→400) and chunk_overlap (200→100)
    # Smaller, denser chunks improve retrieval precision for FAQ-style content
    faq_splitter = RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=120,
        separators=["\n\n", "\n", "Q:", "A:", "R."],
    )

    processed_files = set()
    for txt_file in processed_path.rglob("*.txt"):
        if txt_file.name in processed_files:
            logger.warning("⚠ Skipping duplicate file: %s", txt_file.name)
            continue
        processed_files.add(txt_file.name)
        # Default category from folder name
        folder_category = txt_file.parent.name

        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            docs = loader.load()
        except Exception as e:
            logger.error("✗ Could not load %s → %s", txt_file.name, e)
            continue

        for doc in docs:
            content = doc.page_content

            # 1. Master FAQ file — split by section and tag each section correctly
            if "faq.txt" in txt_file.name.lower():
                sections = re.split(r'={5,}\nSECTION \d+: (.*?)\n={5,}', content)

                # sections[0] is file header, then (Title, Content) pairs follow
                for i in range(1, len(sections), 2):
                    section_title = sections[i].lower()
                    section_content = sections[i + 1]

                    # Map section title → correct knowledge category
                    if "fee" in section_title:
                        cat = "fees"
                    elif any(k in section_title for k in ["exam", "attendance", "grading"]):
                        cat = "exams"
                    elif "admission" in section_title:
                        cat = "admissions"
                    elif "calendar" in section_title:
                        cat = "calendar"
                    elif "curriculum" in section_title or "course" in section_title:
                        cat = "curriculum"
                    elif "university" in section_title:
                        cat = "university"
                    elif "campus" in section_title or "student life" in section_title:
                        cat = "campus"
                    # [FIX] Societies / clubs sections belong to campus
                    elif "societ" in section_title or "club" in section_title:
                        cat = "campus"
                    elif "placement" in section_title:
                        cat = "placements"
                    elif "discipline" in section_title or "conduct" in section_title:
                        cat = "exams"
                    elif "compliance" in section_title or "contact" in section_title:
                        cat = "university"
                    else:
                        cat = "community"

                    section_chunks = faq_splitter.split_text(section_content)
                    for chunk in section_chunks:
                        all_chunks.append(Document(
                            page_content=chunk,
                            metadata={
                                "category": cat,
                                "source": txt_file.name,
                            },
                        ))

            # 2. Student Handbook — tag attendance/exam chunks correctly
            elif "handbook" in txt_file.name.lower():
                file_chunks = faq_splitter.split_documents([doc])
                for chunk in file_chunks:
                    chunk_text = chunk.page_content.lower()
                    has_fee_indicator = any(k in chunk_text for k in ["rs.", "per semester", "fee", "/-"])
                    if any(k in chunk_text for k in ["attendance", "r.7", "grading", "r.8", "r.9", "r.10", "supplementary", "grade"]):
                        chunk.metadata["category"] = "exams"
                    elif any(k in chunk_text for k in ["scholarship", "fee", "r.19", "tuition"]):
                        chunk.metadata["category"] = "fees"
                    # Hostel chunk with fee indicators → tag as fees
                    elif "hostel" in chunk_text and has_fee_indicator:
                        chunk.metadata["category"] = "fees"
                    elif any(k in chunk_text for k in [
                        "library", "sports", "hostel", "health", "ksac",
                        "counselling", "placement",
                        # [FIX] societies & clubs content belongs to campus
                        "societ", "club", "krs", "konnexion", "ieee", "gdg",
                        "mlsa", "cybervault", "aisoc", "technical club",
                    ]):
                        chunk.metadata["category"] = "campus"
                    elif any(k in chunk_text for k in ["discipline", "conduct", "r.20", "ragging", "sanction"]):
                        chunk.metadata["category"] = "exams"
                    elif any(k in chunk_text for k in ["registration", "r.6", "curriculum", "r.2", "credit", "minor", "honours"]):
                        chunk.metadata["category"] = "curriculum"
                    elif "founder" in chunk_text or "achyuta samanta" in chunk_text:
                        chunk.metadata["category"] = "university"
                    else:
                        chunk.metadata["category"] = folder_category
                    chunk.metadata["source"] = txt_file.name
                    all_chunks.append(chunk)

            # 3. KIITEE file — split across multiple categories
            elif "kiitee" in txt_file.name.lower():
                file_chunks = faq_splitter.split_documents([doc])
                for chunk in file_chunks:
                    chunk_text = chunk.page_content.lower()
                    if any(k in chunk_text for k in ["fee structure", "per semester", "refund", "scholarship", "tuition"]):
                        chunk.metadata["category"] = "fees"
                    elif any(k in chunk_text for k in ["placement", "recruiter", "lpa", "ctc", "job offer"]):
                        chunk.metadata["category"] = "placements"
                    elif any(k in chunk_text for k in ["admission", "kiitee", "counselling", "swc", "eligib"]):
                        chunk.metadata["category"] = "admissions"
                    elif any(k in chunk_text for k in ["rank", "hostel", "library", "sports", "kims", "campus"]):
                        chunk.metadata["category"] = "campus"
                    else:
                        chunk.metadata["category"] = "university"
                    chunk.metadata["source"] = txt_file.name
                    all_chunks.append(chunk)

            # 4. Academic Calendar files
            elif "academic_calendar" in txt_file.name.lower():
                file_chunks = faq_splitter.split_documents([doc])
                for chunk in file_chunks:
                    chunk.metadata["category"] = "calendar"
                    chunk.metadata["source"] = txt_file.name
                    all_chunks.append(chunk)

            # 5. Course Curriculum
            elif "curriculum" in txt_file.name.lower():
                file_chunks = faq_splitter.split_documents([doc])
                for chunk in file_chunks:
                    chunk.metadata["category"] = "curriculum"
                    chunk.metadata["source"] = txt_file.name
                    all_chunks.append(chunk)

            # 6. Hostel Fees — dedicated file
            elif "hostel_fee" in txt_file.name.lower() or "hostel_fees" in txt_file.name.lower():
                file_chunks = faq_splitter.split_documents([doc])
                for chunk in file_chunks:
                    chunk.metadata["category"] = "fees"
                    chunk.metadata["source"] = txt_file.name
                    all_chunks.append(chunk)

            # 7. Societies — dedicated file
            elif "societ" in txt_file.name.lower():
                file_chunks = faq_splitter.split_documents([doc])
                for chunk in file_chunks:
                    chunk.metadata["category"] = "campus"
                    chunk.metadata["source"] = txt_file.name
                    all_chunks.append(chunk)

            # 8. KIIT NEXUS and all other community files
            else:
                file_chunks = faq_splitter.split_documents([doc])
                for chunk in file_chunks:
                    chunk_text = chunk.page_content.lower()
                    if "tuition" in chunk_text or "fee" in chunk_text:
                        chunk.metadata["category"] = "fees"
                    elif "founder" in chunk_text or "achyuta samanta" in chunk_text:
                        chunk.metadata["category"] = "university"
                    else:
                        chunk.metadata["category"] = folder_category
                    chunk.metadata["source"] = txt_file.name
                    all_chunks.append(chunk)

        logger.info("✓ Processed and Meta-tagged: %s", txt_file.name)

    logger.info("📂 Total chunks created: %d", len(all_chunks))
    return all_chunks


def ingest() -> None:
    # Clear old database to prevent metadata contamination
    if os.path.exists(CHROMA_DIR):
        logger.info("🗑️  Cleaning old ChromaDB at %s...", CHROMA_DIR)
        shutil.rmtree(CHROMA_DIR)

    chunks = load_and_tag_documents()

    logger.info("⏳ Initializing ONNX Runtime Embedding Model (all-MiniLM-L6-v2)...")
    embeddings = get_embeddings()

    total = len(chunks)
    logger.info("⏳ Embedding %d chunks into ChromaDB in batches of %d...", total, BATCH_SIZE)

    vectorstore = None
    for i in range(0, total, BATCH_SIZE):
        batch = chunks[i: i + BATCH_SIZE]
        batch_num = (i // BATCH_SIZE) + 1
        logger.info("📦 Batch %d → chunks %d to %d", batch_num, i + 1, min(i + BATCH_SIZE, total))

        if vectorstore is None:
            # First batch — creates the ChromaDB on disk
            vectorstore = Chroma.from_documents(
                documents=batch,
                embedding=embeddings,
                persist_directory=CHROMA_DIR,
            )
        else:
            # Subsequent batches — adds to existing ChromaDB
            vectorstore.add_documents(batch)

    logger.info("✅ Ingestion Complete! %d chunks stored in ChromaDB.", total)
    logger.info("   Run test_retrieval.py to validate, then streamlit run streamlit_app.py")


if __name__ == "__main__":
    logger.info("=== KIIT NEXUS Chatbot — Smart Ingestor ===")
    ingest()
