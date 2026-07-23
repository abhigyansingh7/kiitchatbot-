"""
FastAPI REST API for the KIITMate chatbot.

Performance notes:
- The RAG chain is created exactly once (module-level lazy singleton) and
  reused across all requests, reusing the shared embedding/vector-store/LLM
  singletons defined in `rag_chain.py`.
- Blocking chain invocation is offloaded to FastAPI's threadpool via
  `run_in_threadpool` so the async event loop is never blocked by a
  synchronous LangChain call.
- A short-TTL response cache serves byte-identical repeated questions
  instantly without touching the LLM.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime
from typing import List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_chain import (
    IRRELEVANT_RESPONSE,
    build_chain,
    get_cached_response,
    get_random_greeting,
    is_goodbye,
    is_greeting,
    set_cached_response,
)

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("kiitmate.api")

# ---------------------------------------------------------------------------
# Lazy, thread-safe singleton chain
# ---------------------------------------------------------------------------
_chat_chain = None
_chain_lock = threading.Lock()


def get_chain():
    """Return the process-wide chain, building it on first use."""
    global _chat_chain
    if _chat_chain is None:
        with _chain_lock:
            if _chat_chain is None:
                logger.info("Loading RAG chain (first request)...")
                _chat_chain, _ = build_chain()
                logger.info("RAG chain loaded!")
    return _chat_chain


app = FastAPI(
    title="KIIT Nexus Chatbot API",
    description="REST API for KIIT University and KIIT Nexus chatbot",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="User's message")
    session_id: Optional[str] = Field(None, description="Optional session ID for conversation tracking")


class ChatResponse(BaseModel):
    response: str = Field(..., description="Chatbot's response")
    session_id: str = Field(..., description="Session ID for the conversation")
    sources: Optional[List[str]] = Field(None, description="Source documents used for the response")


class HealthResponse(BaseModel):
    status: str
    message: str


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Welcome to KIIT Nexus Chatbot API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    return HealthResponse(
        status="healthy",
        message="KIIT Nexus Chatbot API is running",
    )


def _invoke_chain_sync(user_message: str) -> dict:
    """Blocking chain invocation, run inside a worker thread."""
    return get_chain().invoke({"question": user_message})


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(request: ChatRequest):
    user_message = request.message.strip()
    session_id = request.session_id or f"session_{datetime.now().strftime('%Y%m%d%H%M%S%f')}"

    if is_greeting(user_message):
        return ChatResponse(
            response=get_random_greeting(),
            session_id=session_id,
            sources=[],
        )

    if is_goodbye(user_message):
        return ChatResponse(
            response="Goodbye! Feel free to return if you have more questions about KIIT. Have a great day!",
            session_id=session_id,
            sources=[],
        )

    cached = get_cached_response(user_message)
    if cached is not None:
        logger.info("Serving cached response for repeated question.")
        return ChatResponse(
            response=cached["response"],
            session_id=session_id,
            sources=cached["sources"],
        )

    try:
        result = await run_in_threadpool(_invoke_chain_sync, user_message)
        response_text = result.get("answer", "I apologize, but I couldn't generate a response. Please try again.")
        source_documents = result.get("source_documents", [])

        sources: List[str] = []
        seen_sources = set()
        for doc in source_documents:
            source_info = doc.metadata.get("source", "Unknown")
            if source_info not in seen_sources:
                sources.append(source_info)
                seen_sources.add(source_info)

        top_sources = sources[:5]
        set_cached_response(user_message, {"response": response_text, "sources": top_sources})

        return ChatResponse(
            response=response_text,
            session_id=session_id,
            sources=top_sources,
        )

    except Exception as e:
        logger.exception("Error processing chat request")
        raise HTTPException(
            status_code=500,
            detail=f"Error processing your request: {str(e)}",
        )


@app.get("/greeting", tags=["Utilities"])
async def get_greeting():
    return {"greeting": get_random_greeting()}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(
        "fastapi_server:app",
        host="0.0.0.0",
        port=port,
        reload=(port == 8000),
    )
