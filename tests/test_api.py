"""Backend API and mocked-DB persistence tests for Phase 6.

Note: Database persistence tests here use an isolated SQLite test database (clearly
distinct from live PostgreSQL integration, which is pending local PostgreSQL startup).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.database import AnalysisRepository, Base, DatabaseManager
from src.verification import (
    EvidenceRanker,
    EvidenceRetriever,
    EvidenceVerificationPipeline,
    GeminiVerificationService,
    NLIAssessment,
    SearchProvider,
    SearchQuery,
    SearchResponse,
    SearchResultItem,
    SearchStatus,
)


@pytest.fixture()
def api_client(tmp_path: Path):
    db_file = tmp_path / "test_factora.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    app = create_app(database_url=db_url)
    with TestClient(app) as client:
        # Create schema on the isolated test DB
        Base.metadata.create_all(bind=app.state.db_manager.engine)
        yield client


def test_health_ready_and_openapi_docs(api_client: TestClient) -> None:
    r_health = api_client.get("/api/v1/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["status"] == "ok"
    assert data["models"]["bilstm"] != "unavailable"
    assert data["models"]["bert"] == "unavailable"
    assert data["models"]["hybrid"] == "unavailable"

    r_ready = api_client.get("/api/v1/ready")
    assert r_ready.status_code == 200
    assert r_ready.json()["ready"] is True
    assert r_ready.json()["ml_ready"] is True

    assert api_client.get("/docs").status_code == 200
    assert api_client.get("/openapi.json").status_code == 200


def test_models_listing_and_metadata(api_client: TestClient) -> None:
    r_list = api_client.get("/api/v1/models")
    assert r_list.status_code == 200
    models = {m["model_id"]: m for m in r_list.json()}
    assert set(models.keys()) == {"bilstm", "bert", "hybrid"}
    assert models["bilstm"]["available"] is True
    assert models["bert"]["available"] is False
    assert models["hybrid"]["available"] is False

    r_one = api_client.get("/api/v1/models/bilstm")
    assert r_one.status_code == 200
    assert r_one.json()["parameter_count"] == 4499970

    assert api_client.get("/api/v1/models/unknown_xyz").status_code == 404


def test_predict_bilstm_and_untrained_rejections(api_client: TestClient) -> None:
    r_ok = api_client.post(
        "/api/v1/predict",
        json={
            "headline": "Senate Passes Budget Bill",
            "text": "The Senate voted late Thursday to approve the annual spending package.",
            "model": "bilstm",
            "include_explanation": False,
        },
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["persistence_status"] == "persisted"
    assert body["prediction"]["predicted_label"] in {"FAKE", "REAL"}
    assert body["prediction"]["is_calibrated"] is True

    # Untrained BERT and Hybrid must be rejected with 503
    r_bert = api_client.post(
        "/api/v1/predict",
        json={"headline": "Test", "text": "Test body", "model": "bert"},
    )
    assert r_bert.status_code == 503
    assert r_bert.json()["error"] == "model_unavailable"

    r_hyb = api_client.post(
        "/api/v1/predict",
        json={"headline": "Test", "text": "Test body", "model": "hybrid"},
    )
    assert r_hyb.status_code == 503

    # Blank input rejected with 422
    r_bad = api_client.post(
        "/api/v1/predict",
        json={"headline": "   ", "text": "Valid text", "model": "bilstm"},
    )
    assert r_bad.status_code == 422


def test_verify_unconfigured_and_mocked_success(api_client: TestClient) -> None:
    # Without search credentials -> explicit not_configured, no fabricated evidence
    r_unconf = api_client.post(
        "/api/v1/verify",
        json={
            "headline": "NASA launched Artemis I on Nov. 16, 2022.",
            "text": "NASA launched the Artemis I rocket from Kennedy Space Center on Nov. 16, 2022.",
            "max_claims": 3,
        },
    )
    assert r_unconf.status_code == 200
    ver = r_unconf.json()["verification"]
    assert ver["summary"]["search_status"] == "not_configured"
    assert ver["summary"]["insufficient_evidence_count"] >= 1

    # Mocked verification pipeline
    class _MockSearch(SearchProvider):
        provider_name = "mock_search"
        def is_configured(self) -> bool: return True
        def search(self, query: SearchQuery, max_results: int = 5) -> SearchResponse:
            return SearchResponse(
                status=SearchStatus.OK,
                provider="mock_search",
                results=(
                    SearchResultItem(
                        claim_id=query.claim_id,
                        query_id=query.query_id,
                        title="NASA Artemis I",
                        url="https://www.nasa.gov/artemis-1",
                        domain="nasa.gov",
                        snippet="NASA launched the Artemis I rocket on November 16, 2022.",
                        published_date="2022-11-16",
                        provider="mock_search",
                    ),
                ),
            )

    class _MockRetriever(EvidenceRetriever):
        def retrieve(self, item: SearchResultItem):
            from src.verification import RetrievedEvidence
            return [
                RetrievedEvidence(
                    evidence_id="ev_mock_1",
                    claim_id=item.claim_id,
                    source_title=item.title,
                    publisher=item.domain,
                    original_url=item.url,
                    canonical_url=item.url,
                    publication_date=item.published_date,
                    retrieval_timestamp="2026-12-27T00:00:00Z",
                    passage=item.snippet,
                    retrieval_method="search_snippet_only",
                    content_status="snippet_only_mocked",
                )
            ]

    class _MockNLI:
        def assess(self, evidence_id: str, claim_id: str, premise_passage: str, hypothesis_claim: str) -> NLIAssessment:
            return NLIAssessment(
                evidence_id=evidence_id,
                claim_id=claim_id,
                relationship="entailment",
                scores={"entailment": 0.92, "contradiction": 0.03, "neutral": 0.05},
                model_id="mock-nli",
                passage=premise_passage,
            )

    api_client.app.state.verification_service.pipeline = EvidenceVerificationPipeline(
        search_provider=_MockSearch(),
        retriever=_MockRetriever(),
        ranker=EvidenceRanker(),
        nli_verifier=_MockNLI(),  # type: ignore[arg-type]
        gemini_service=GeminiVerificationService(api_key="", model_name=""),
    )

    r_mock = api_client.post(
        "/api/v1/verify",
        json={
            "headline": "NASA launched Artemis I on Nov. 16, 2022.",
            "text": "NASA launched Artemis I on Nov. 16, 2022.",
            "max_claims": 3,
        },
    )
    assert r_mock.status_code == 200
    assert r_mock.json()["verification"]["summary"]["supported_count"] == 1


def test_analyze_partial_history_statistics_and_cors(api_client: TestClient) -> None:
    # Combined BiLSTM + verification
    r_full = api_client.post(
        "/api/v1/analyze",
        json={
            "headline": "NASA launched Artemis I on Nov. 16, 2022.",
            "text": "NASA launched Artemis I on Nov. 16, 2022.",
            "model": "bilstm",
            "include_verification": True,
            "include_explanation": False,
        },
        headers={"Origin": "http://localhost:5173"},
    )
    assert r_full.status_code == 200
    assert r_full.headers.get("access-control-allow-origin") == "http://localhost:5173"
    aid = r_full.json()["analysis_id"]
    assert r_full.json()["execution_status"] == "completed"

    # Partial result: untrained BERT + verification still succeeds partially
    r_partial = api_client.post(
        "/api/v1/analyze",
        json={
            "headline": "NASA launched Artemis I on Nov. 16, 2022.",
            "text": "NASA launched Artemis I on Nov. 16, 2022.",
            "model": "bert",
            "include_verification": True,
        },
    )
    assert r_partial.status_code == 200
    assert r_partial.json()["execution_status"] == "partial"
    assert r_partial.json()["ml_prediction"] is None
    assert r_partial.json()["verification"] is not None

    # History listing & filtering
    r_hist = api_client.get("/api/v1/history?page=1&page_size=10&model=bilstm&q=NASA")
    assert r_hist.status_code == 200
    assert r_hist.json()["total"] == 1

    # History detail & invalid UUID
    r_det = api_client.get(f"/api/v1/history/{aid}")
    assert r_det.status_code == 200
    assert r_det.json()["analysis_id"] == aid
    assert len(r_det.json()["claims"]) >= 1

    assert api_client.get("/api/v1/history/not-a-uuid").status_code == 422

    # Statistics
    r_stats = api_client.get("/api/v1/statistics")
    assert r_stats.status_code == 200
    assert r_stats.json()["total_analyses"] == 2

    # Delete & 404 after delete
    r_del = api_client.delete(f"/api/v1/history/{aid}")
    assert r_del.status_code == 200
    assert api_client.get(f"/api/v1/history/{aid}").status_code == 404


def test_database_transaction_rollback(tmp_path: Path) -> None:
    db_mgr = DatabaseManager(f"sqlite:///{(tmp_path / 'rollback.db').as_posix()}")
    Base.metadata.create_all(bind=db_mgr.engine)

    with pytest.raises(RuntimeError):
        with db_mgr.session_scope() as session:
            AnalysisRepository(session).save_analysis(
                headline="Rollback Test",
                article_text="Body",
                analysis_mode="ml_only",
                selected_model="bilstm",
                model_version="1.0.0",
                execution_status="completed",
                failure_info=None,
                total_duration_ms=10.0,
            )
            raise RuntimeError("Simulated failure")

    with db_mgr.session_scope() as session:
        _, total = AnalysisRepository(session).list_analyses()
        assert total == 0
    db_mgr.dispose()
