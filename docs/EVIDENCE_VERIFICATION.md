# FactoraAI — Evidence Verification Engine

**Phase:** 5 — Evidence Verification Engine  
**CLI Entry Point:** `scripts/verify_news.py`  
**Core Package:** `src/verification/`

---

## 1. Architecture & Distinction from ML Classification

`FactoraAI` strictly separates:
1. **ML Classification (`NewsPredictor`):** Classifies stylistic/dataset similarity (`0 = FAKE`, `1 = REAL`) using trained local models (currently BiLSTM; BERT and Hybrid pending training).
2. **Evidence Verification (`EvidenceVerificationPipeline`):** Extracts verifiable factual claims, queries external search providers, retrieves and sanitizes source passages, ranks relevance, evaluates textual entailment via NLI, aggregates claim-level verdicts, and generates an evidence-grounded summary.

Neither classifier confidence nor LLM/NLI output constitutes absolute proof of factual truth.

```text
Headline + Article
 → ClaimExtractor (Gemini structured output OR deterministic rule-based fallback)
 → QueryGenerator (unbiased, entity/date/location-anchored queries)
 → SearchProvider (Tavily / Brave via SEARCH_PROVIDER + SEARCH_API_KEY)
 → EvidenceRetriever (SSRF-safe HTTP/HTTPS + redirect check + snippet fallback)
 → EvidenceProcessor (HTML cleaning, prompt-injection stripping, syndication dedup)
 → EvidenceRanker (lexical + TF-IDF cosine + recency + source independence)
 → NLIVerifier (CPU pretrained NLI, dynamic id2label, premise=evidence, hyp=claim)
 → VerdictAggregator (SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE)
 → GeminiVerificationService (validated evidence_id citations + non-LLM fallback)
```

---

## 2. Configuration & Cost Controls (`.env.example`)

| Variable | Default / Example | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | *(empty)* | Optional Gemini API key (`google-genai`) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Configurable Gemini model ID |
| `SEARCH_PROVIDER` | `tavily` | `tavily` or `brave` |
| `SEARCH_API_KEY` | *(empty)* | Search provider API key (never committed) |
| `NLI_MODEL` | `cross-encoder/nli-deberta-v3-small` | Pretrained NLI model ID |
| `VERIFICATION_DEVICE` | `cpu` | Keeps NLI off 6 GB GPU VRAM |
| `MAX_CLAIMS` | `5` | Max extracted claims per article |
| `MAX_SEARCH_QUERIES_PER_CLAIM` | `3` | Search cost/latency cap |
| `MAX_SEARCH_RESULTS_PER_QUERY` | `5` | Search hits per query |
| `MAX_EVIDENCE_PER_CLAIM` | `5` | Top ranked passages passed to NLI |
| `REQUEST_TIMEOUT_SECONDS` | `15` | HTTP timeout for search & page retrieval |

---

## 3. Security & Reliability Precautions

- **SSRF Protection (`validate_public_url`):** Permits only `http`/`https`, resolves hostnames before connecting, blocks private, loopback (`127.0.0.1`), link-local (`169.254.0.0/16`), multicast, and reserved IPs, and validates every redirect hop (`max_redirects=3`).
- **Untrusted Content & Prompt Injection:** Limits page downloads (`2 MB`), enforces `text/html` / `text/plain` / `application/xhtml+xml`, decomposes `<script>`, `<style>`, `<nav>`, `<footer>`, and strips prompt-injection directives (`sanitize_untrusted_text`).
- **Citation & Snippet Integrity:** Search snippets are explicitly labeled `retrieval_method="search_snippet_only"`. `GeminiVerificationService` validates all returned `evidence_ids` against retrieved evidence and rejects hallucinated IDs.
- **Syndication Deduplication:** Matching normalized passages across different domains are grouped (`syndication_group_id`) and flagged `is_syndicated_copy=True` so syndicated copies are not counted as independent corroboration.

---

## 4. Current Status & Known Limitations

- **Fully Functional Offline / With Mocked Tests:** Claim extraction fallback, query generation, SSRF validation, HTML cleaning/sanitization, syndication deduplication, TF-IDF ranking, NLI label-map resolution, verdict aggregation, Gemini fallback, and combined BiLSTM + verification integration (`tests/test_verification.py`).
- **Requires Credentials for Live Execution:** `SEARCH_API_KEY` and `GEMINI_API_KEY` are currently unset in `.env`, so live external search returns `search_status="not_configured"` and `INSUFFICIENT_EVIDENCE` (never fabricated results).
- **NLI Model Download:** `NLIVerifier` loads `cross-encoder/nli-deberta-v3-small` lazily on CPU on first live NLI call.

## 5. CLI Usage

```powershell
.\.venv\Scripts\python.exe scripts\verify_news.py --model bilstm --headline "..." --text "..."
```
