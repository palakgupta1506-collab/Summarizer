from app.main import health_check

def test_health_endpoint_reports_service_readiness() -> None:
    response = health_check()

    assert response.model_dump() == {
        "status": "ok",
        "service": "research-summarizer-api",
        "version": "0.1.0",
    }
