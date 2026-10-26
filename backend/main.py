"""
Fragment Mapper -- FastAPI Application (v3)

Three-stage pipeline:
1. Four signals: embedding (HF API), TF-IDF, VADER sentiment, lexical profile
2. Six deterministic rules: neighbours, strays, rifts, forks, echoes, shifts
3. Claude Haiku narrates what the rules found

Architecture: AI handles language. Code handles judgment. Humans make decisions.
"""

import asyncio
import json
import os
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

load_dotenv(Path(__file__).parent.parent / ".env")


# =============================================================================
# Configuration
# =============================================================================

MIN_FRAGMENTS = 2
MAX_FRAGMENTS = 20
MIN_FRAGMENT_WORDS = 5
MAX_FRAGMENT_WORDS = 200

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()

# Paths
BASE_DIR = Path(__file__).parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"

# Nothing about a request is recorded: no request bodies, no IP addresses, no counts,
# no accounts, no cookies. Log lines carry startup state and exception types only.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fragment-mapper")


# =============================================================================
# Global state (set during lifespan)
# =============================================================================

analyser = None
narrator = None

# Concurrency gate -- up to 3 concurrent analyses.
# Additional requests wait in a queue (up to 60 seconds) rather than being rejected.
MAX_CONCURRENT_ANALYSES = 3
analysis_semaphore = asyncio.Semaphore(MAX_CONCURRENT_ANALYSES)


# =============================================================================
# Lifespan
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise analyser and narrator at startup, clean up on shutdown."""
    global analyser, narrator

    logger.info("Initialising fragment analyser...")

    if not HF_TOKEN:
        logger.warning("HF_TOKEN not set -- embedding will fail at analysis time")

    from src.fragment_analyser import FragmentAnalyser
    analyser = FragmentAnalyser(hf_token=HF_TOKEN)
    logger.info("Fragment analyser ready (VADER lexicon loaded, HF API configured)")

    # Stage 3: Haiku narrator
    if OPENROUTER_API_KEY:
        from backend.narrator import FragmentNarrator
        narrator = FragmentNarrator(api_key=OPENROUTER_API_KEY)
        logger.info("Narrator ready (Claude Haiku via OpenRouter)")
    else:
        logger.warning("OPENROUTER_API_KEY not set -- narrator disabled")
        narrator = None

    logger.info("Fragment Mapper ready")
    yield

    logger.info("Shutting down")


# =============================================================================
# App
# =============================================================================

app = FastAPI(
    title="Fragment Mapper",
    description="See the shape of your scattered thinking.",
    lifespan=lifespan,
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch all unhandled exceptions and return them as JSON with details."""
    logger.error(f"Unhandled exception: {type(exc).__name__}")
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"},
    )


# =============================================================================
# Request/Response models
# =============================================================================

class AnalyseRequest(BaseModel):
    """Input: a list of text fragments."""
    fragments: list[str]

    @field_validator("fragments")
    @classmethod
    def validate_fragments(cls, v):
        if len(v) < MIN_FRAGMENTS:
            raise ValueError(f"At least {MIN_FRAGMENTS} fragments required")
        if len(v) > MAX_FRAGMENTS:
            raise ValueError(f"At most {MAX_FRAGMENTS} fragments allowed")

        for i, fragment in enumerate(v):
            word_count = len(fragment.split())
            if word_count < MIN_FRAGMENT_WORDS:
                raise ValueError(
                    f"Fragment {i + 1} has {word_count} words "
                    f"(minimum {MIN_FRAGMENT_WORDS})"
                )
            if word_count > MAX_FRAGMENT_WORDS:
                raise ValueError(
                    f"Fragment {i + 1} has {word_count} words "
                    f"(maximum {MAX_FRAGMENT_WORDS})"
                )

        return v


class ClarifyRequest(BaseModel):
    """Input: a clarification disputing one finding."""
    fragment_a: str
    fragment_b: str = ""
    rule_type: str
    original_finding: str
    scores: dict = {}
    clarification: str

    @field_validator("rule_type")
    @classmethod
    def validate_rule_type(cls, v):
        allowed = {"neighbour", "stray", "rift", "fork", "echo", "shift"}
        if v not in allowed:
            raise ValueError(f"rule_type must be one of {allowed}")
        return v

    @field_validator("clarification")
    @classmethod
    def validate_clarification(cls, v):
        v = v.strip()
        if not v:
            raise ValueError("Clarification text is required")
        if len(v) > 1000:
            raise ValueError("Clarification must be under 1000 characters")
        return v


# =============================================================================
# Frontend Routes
# =============================================================================

@app.get("/", response_class=HTMLResponse)
async def serve_frontend():
    """Serve the single-page frontend."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return HTMLResponse(
        content=index_path.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
    )


# Serve static frontend assets (JS, CSS, lib/)
app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend-static")


@app.get("/health")
async def health():
    """Health check endpoint. Reports whether the server can accept an analysis."""
    return {
        "status": "ok",
        "analyser_loaded": analyser is not None,
        "narrator_available": narrator is not None,
        "active_analyses": MAX_CONCURRENT_ANALYSES - analysis_semaphore._value,
        "max_concurrent": MAX_CONCURRENT_ANALYSES,
        "hf_token_set": bool(HF_TOKEN),
    }


# =============================================================================
# Analysis Routes
# =============================================================================

@app.post("/api/analyse")
async def analyse(body: AnalyseRequest):
    """
    Full analysis pipeline.

    Stage 1: Four signals (embedding, TF-IDF, sentiment, lexical profile)
    Stage 2: Six rules (neighbours, strays, rifts, forks, echoes, shifts)
    Stage 3: Haiku narration (optional, depends on API key)
    """
    if analyser is None:
        raise HTTPException(status_code=503, detail="Analyser not initialised")

    # Concurrency gate -- up to 3 concurrent, then queue with timeout.
    try:
        await asyncio.wait_for(analysis_semaphore.acquire(), timeout=60)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=503,
            detail="All analysis slots are busy. Please try again in a moment.",
        )

    try:
        # Stage 1 + Stage 2 (async -- HF API call is async, rest is sync within)
        try:
            analysis_dict = await analyser.analyse(body.fragments)
        except Exception as e:
            logger.error(f"Analysis failed: {type(e).__name__}")
            raise HTTPException(status_code=500, detail=f"Analysis error: {type(e).__name__}")

        # Stage 3: Narration (async)
        narrative = None
        if narrator is not None:
            try:
                narrative = await narrator.narrate(analysis_dict)
            except Exception as e:
                logger.error(f"Narrator failed: {type(e).__name__}")
                narrative = None


        return {
            "analysis": analysis_dict,
            "narrative": narrative,
        }
    finally:
        analysis_semaphore.release()


@app.post("/api/analyse/stream")
async def analyse_stream(body: AnalyseRequest):
    """
    Analysis with streaming narration.

    Stage 1 + Stage 2 return immediately via SSE.
    Stage 3 (Haiku) streams as Server-Sent Events.
    """
    if analyser is None:
        raise HTTPException(status_code=503, detail="Analyser not initialised")

    # Concurrency gate -- up to 3 concurrent, then queue with timeout.
    try:
        await asyncio.wait_for(analysis_semaphore.acquire(), timeout=60)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=503,
            detail="All analysis slots are busy. Please try again in a moment.",
        )

    try:
        # Stage 1 + Stage 2 (async)
        try:
            analysis_dict = await analyser.analyse(body.fragments)
        except Exception as e:
            logger.error(f"Stream analysis failed: {type(e).__name__}")
            raise HTTPException(status_code=500, detail=f"Analysis error: {type(e).__name__}")

    finally:
        analysis_semaphore.release()

    async def event_stream():
        # First event: analysis data (Stage 1 + Stage 2)
        yield f"event: analysis\ndata: {json.dumps(analysis_dict)}\n\n"

        # Stream narration if available (async)
        if narrator is not None:
            try:
                async for chunk in narrator.narrate_stream(analysis_dict):
                    yield f"event: narrative\ndata: {json.dumps({'text': chunk})}\n\n"
                yield f"event: narrative_done\ndata: {{}}\n\n"
            except Exception as e:
                logger.error(f"Narrator stream failed: {type(e).__name__}")
                yield f"event: narrative_error\ndata: {json.dumps({'error': str(e)})}\n\n"
        else:
            yield f"event: narrative_unavailable\ndata: {{}}\n\n"

        yield f"event: done\ndata: {{}}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# Clarify Route
# =============================================================================

@app.post("/api/clarify")
async def clarify_finding(body: ClarifyRequest):
    """
    Re-run the pipeline on combined text (original fragments + clarification)
    and return updated scores + revised narrative.

    The student's clarification is additional input to Stage 1. The same
    deterministic rules apply to the new signals. Scores may change because
    the input changed. The architecture holds: AI qualifies, code judges.
    """
    if narrator is None:
        raise HTTPException(
            status_code=503,
            detail="Narrator not available — cannot revise finding",
        )

    # Re-run Stage 1 with combined text for pair-based rules
    combined_a = body.fragment_a + "\n\n" + body.clarification
    old_scores = body.scores
    new_scores = {}
    score_deltas = {}

    if body.rule_type in {"rift", "fork", "echo", "neighbour"} and body.fragment_b:
        try:
            from src.fragment_analyser import (
                compute_embeddings, compute_tfidf_signals,
                compute_sentiment, compute_lexical_profile,
            )

            # Compute new signals on [combined_a, fragment_b]
            fragments_pair = [combined_a, body.fragment_b]

            sim_matrix, _ = await compute_embeddings(fragments_pair, HF_TOKEN)
            tfidf_sim, _, _ = compute_tfidf_signals(fragments_pair)
            sentiments = compute_sentiment(fragments_pair)
            lex_a = compute_lexical_profile(combined_a)
            lex_b = compute_lexical_profile(body.fragment_b)

            new_scores = {
                "embedding_similarity": float(sim_matrix[0][1]),
                "tfidf_similarity": float(tfidf_sim[0][1]),
                "sentiment_a": sentiments[0]["compound"],
                "sentiment_b": sentiments[1]["compound"],
                "sentiment_delta": abs(sentiments[0]["compound"] - sentiments[1]["compound"]),
            }

            # Compute deltas against old scores
            for key in new_scores:
                if key in old_scores:
                    old_val = float(old_scores[key])
                    new_val = new_scores[key]
                    score_deltas[key] = {
                        "old": round(old_val, 3),
                        "new": round(new_val, 3),
                        "delta": round(new_val - old_val, 3),
                    }

        except Exception as e:
            logger.warning(f"Signal recomputation failed, falling back to narration-only: {type(e).__name__}")
            new_scores = old_scores
    else:
        # For stray/shift: need full fragment set to re-score properly.
        # Fall back to narration-only revision.
        new_scores = old_scores

    try:
        revised = await narrator.revise_finding(
            rule_type=body.rule_type,
            fragment_a=body.fragment_a,
            fragment_b=body.fragment_b or None,
            original_finding=body.original_finding,
            scores=new_scores,
            score_deltas=score_deltas,
            clarification=body.clarification,
        )
    except Exception as e:
        logger.error(f"Clarify failed: {type(e).__name__}")
        raise HTTPException(
            status_code=500,
            detail=f"Revision failed: {type(e).__name__}",
        )

    return {
        "revised_narrative": revised,
        "new_scores": new_scores,
        "score_deltas": score_deltas,
    }
