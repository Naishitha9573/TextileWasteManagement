import sys
import io
import os
import uuid
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url

# Add Backend folder to path for import convenience
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import app
import database as database_module
import main as main_module
from database import (
    _database_target,
    configure_database_url,
    init_db,
    normalize_database_url,
    redact_database_error,
)
import algorithms
from app_datasets.dataset_loader import load_dataset_info, load_dataset_catalog

client = TestClient(app)


def test_postgres_url_normalization():
    urls = (
        "postgres://user:password@db.example.com:5432/textile",
        "postgresql://user:password@db.example.com:5432/textile",
        "postgresql+psycopg://user:password@db.example.com:5432/textile",
    )

    for url in urls:
        normalized = normalize_database_url(url)
        assert make_url(normalized).drivername == "postgresql+psycopg2"

    engine = create_engine(normalize_database_url(urls[-1]))
    try:
        assert engine.dialect.dbapi.__name__ == "psycopg2"
    finally:
        engine.dispose()


def test_external_postgres_url_defaults_to_ssl_without_overriding_explicit_mode():
    external_url = "postgresql+psycopg://user:password@db.example.com:5432/textile"
    local_url = "postgresql://user:password@database:5432/textile"
    explicit_url = f"{external_url}?sslmode=verify-full"

    configured_external_url = make_url(configure_database_url(external_url))
    configured_local_url = make_url(configure_database_url(local_url))
    configured_explicit_url = make_url(configure_database_url(explicit_url))

    assert configured_external_url.drivername == "postgresql+psycopg2"
    assert configured_external_url.query["sslmode"] == "require"
    assert configured_local_url.drivername == "postgresql+psycopg2"
    assert "sslmode" not in configured_local_url.query
    assert configured_explicit_url.drivername == "postgresql+psycopg2"
    assert configured_explicit_url.query["sslmode"] == "verify-full"


def test_database_diagnostics_redact_connection_identifiers_and_secrets():
    url = (
        "postgresql+psycopg2://deploy-user:p%40ssword@db.example.com:5432/"
        "textile_prod?sslmode=require"
    )
    diagnostic = redact_database_error(
        'password authentication failed for user "deploy-user" at '
        '"db.example.com" (203.0.113.8), database "textile_prod"; '
        "password=p@ssword",
        url,
    )

    assert "password authentication failed" in diagnostic
    assert "deploy-user" not in diagnostic
    assert "db.example.com" not in diagnostic
    assert "textile_prod" not in diagnostic
    assert "p@ssword" not in diagnostic
    assert "203.0.113.8" not in diagnostic
    assert _database_target(url) == {
        "driver": "postgresql+psycopg2",
        "sslmode": "require",
    }


def test_health_reports_primary_database_failure_without_leaking_identifiers(
    monkeypatch, capsys
):
    def fail_connect():
        raise RuntimeError(
            'password authentication failed for user "db-user"; '
            'connection to server at "db.example.com" (203.0.113.8)'
        )

    monkeypatch.setattr(database_module.engine, "connect", fail_connect)
    monkeypatch.setattr(main_module.mongo, "get_mongo_db", lambda: None)

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "error"
    assert response.json()["postgresql_connected"] is False
    log = capsys.readouterr().out
    assert "password authentication failed" in log
    assert "db-user" not in log
    assert "db.example.com" not in log
    assert "203.0.113.8" not in log


def test_health_reports_lazy_model_state_without_loading_runtime(monkeypatch):
    from app.services import fabric_classifier

    monkeypatch.setattr(fabric_classifier, "_classifier", None)

    def fail_if_loaded(self):
        pytest.fail("Health check should not load the ML runtime")

    monkeypatch.setattr(fabric_classifier.FabricClassifier, "_load_runtime", fail_if_loaded)
    monkeypatch.setattr(main_module.mongo, "get_mongo_db", lambda: None)

    response = client.get("/health")
    payload = response.json()

    assert response.status_code == 200
    assert payload["model_loaded"] is False
    assert payload["device"] == "unloaded"
    assert payload["model_status"] in {"deferred", "checkpoint_missing"}
    assert payload["model_available"] is payload["checkpoint_available"]


def test_health_logs_fabric_status_exception_without_exposing_details(
    monkeypatch, capsys
):
    secret_detail = "sensitive diagnostic detail"

    class FailingClassifier:
        def health(self):
            raise RuntimeError(secret_detail)

    monkeypatch.setattr(
        main_module,
        "get_fabric_classifier",
        lambda load_model=False: FailingClassifier(),
    )
    monkeypatch.setattr(main_module.mongo, "get_mongo_db", lambda: None)

    response = client.get("/health")
    captured = capsys.readouterr()

    assert response.status_code == 200
    assert response.json()["model_status"] == "unavailable"
    assert "[HEALTH] Fabric status check failed exception=RuntimeError" in captured.out
    assert "sensitive diagnostic detail" not in captured.out
    assert "sensitive diagnostic detail" not in captured.err


@pytest.fixture(scope="module", autouse=True)
def setup_db():
    # conftest.py pins DATABASE_URL to an explicit isolated test database
    # (SQLite by default, or TEST_DATABASE_URL if provided). Never touch a
    # production database file here.
    init_db()
    
    # Explicitly seed test users
    from database import SessionLocal, User
    from auth import get_password_hash
    db = SessionLocal()
    try:
        default_users = [
            ("admin", "admin@textilewaste.org", "admin123", "Administrator"),
            ("recycler", "operator@recyclingfacility.com", "recycler123", "Recycling Facility Operator"),
            ("sustainability", "manager@sustainability.org", "sustainability123", "Sustainability Manager"),
            ("manufacturer", "waste@textilemanufacturer.com", "manufacturer123", "Textile Manufacturer"),
        ]
        for username, email, password, role in default_users:
            exists = db.query(User).filter(User.username == username).first()
            if not exists:
                hashed = get_password_hash(password)
                user = User(username=username, email=email, hashed_password=hashed, role=role)
                db.add(user)
        db.commit()
    finally:
        db.close()
    yield



def test_dataset_info_resolves_datasets_folder():
    backend_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    info = load_dataset_info("deepfashion", root=backend_root)

    assert info["exists"] is True
    assert info["path"].endswith(os.path.join("datasets", "deepfashion"))


def test_dataset_catalog_uses_real_dataset_files():
    backend_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    catalog = load_dataset_catalog(root=backend_root)

    names = {item["name"] for item in catalog}
    assert "fashion_mnist" in names
    assert "sustainable_dataset" in names

    fashion_item = next(item for item in catalog if item["name"] == "fashion_mnist")
    sustainable_item = next(item for item in catalog if item["name"] == "sustainable_dataset")

    assert fashion_item["categories"]
    assert sustainable_item["categories"]

# 1. TEST SCORING ALGORITHMS
def test_circularity_scoring():
    # Test high quality organic cotton
    scores = algorithms.calculate_scores(
        fabric_type="Cotton",
        condition="Excellent",
        category="Reusable",
        damage=False,
        contamination=False
    )
    
    assert scores["overall_circularity_score"] >= 85
    assert scores["circularity_category"] == "Excellent Recovery Potential"
    
    # Test contaminated polyester
    scores_bad = algorithms.calculate_scores(
        fabric_type="Polyester",
        condition="Contaminated",
        category="Hazardous Textile Waste",
        damage=True,
        contamination=True
    )
    
    assert scores_bad["overall_circularity_score"] < 30
    assert scores_bad["circularity_category"] == "Disposal Recommended"

def test_environmental_savings():
    # Test cotton environmental calculator
    savings = algorithms.calculate_environmental_impact("Cotton", 100.0, "Recyclable")
    
    assert savings["co2_savings"] == 220.0  # 100 * 2.2
    assert savings["water_savings"] == 250000.0  # 100 * 2500.0
    assert savings["landfill_reduction"] == 100.0
    
    # Test hazardous waste savings
    savings_haz = algorithms.calculate_environmental_impact("Cotton", 100.0, "Hazardous Textile Waste")
    assert savings_haz["co2_savings"] == 0.0
    assert savings_haz["water_savings"] == 0.0
    assert savings_haz["landfill_reduction"] == 0.0

# 2. TEST ENDPOINTS VIA FASTAPI TESTCLIENT
def test_auth_and_routing():
    # Test oauth registration/login mock endpoint
    oauth_payload = {
        "email": "test_pytest_user@textilewaste.org",
        "name": "Pytest OAuth User"
    }
    
    res = client.post("/api/auth/oauth-mock", json=oauth_payload)
    assert res.status_code == 200
    data = res.json()
    assert "access_token" in data
    assert data["role"] == "Recycling Facility Operator"
    
    token = data["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # Test fetch profile details
    res_profile = client.get("/api/auth/me", headers=headers)
    assert res_profile.status_code == 200
    assert res_profile.json()["username"] == "test_pytest_user"
    
    # Test list batches (should be empty/have seed batches depending on startup)
    res_batches = client.get("/api/batches", headers=headers)
    assert res_batches.status_code == 200
    batches = res_batches.json()
    assert len(batches) >= 0

    res_dashboard = client.get("/api/analytics/executive", headers=headers)
    assert res_dashboard.status_code == 200


def test_registration_and_password_login():
    username = f"deploy-check-{uuid.uuid4().hex}"
    email = f"{username}@example.org"
    payload = {
        "username": username,
        "email": email,
        "password": "test-password-for-isolated-suite",
        "role": "Recycling Facility Operator",
    }

    registration = client.post("/api/auth/register", json=payload)
    assert registration.status_code == 200

    login = client.post(
        "/api/auth/token",
        json={"username": username, "password": payload["password"]},
    )
    assert login.status_code == 200
    assert login.json()["access_token"]


def test_health_aliases_and_api_docs():
    for path in ("/health", "/api/health"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    assert client.get("/docs").status_code == 200


def test_vercel_frontend_cors_preflight():
    origin = "https://textile-waste-psi.vercel.app"
    response = client.options(
        "/api/auth/token",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,authorization",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin
    assert "POST" in response.headers["access-control-allow-methods"]
    assert "content-type" in response.headers["access-control-allow-headers"].lower()


def test_model_status_loads_classifier_before_reporting_ready(monkeypatch):
    from app.services import fabric_classifier

    monkeypatch.setattr(fabric_classifier, "_classifier", None)
    expected_classes = [
        "Cotton", "Denim", "Fleece", "Nylon", "Polyester",
        "Silk", "Terrycloth", "Viscose", "Wool",
    ]

    def load_model(self):
        self.model = object()
        self.class_names = expected_classes
        self.device = "cpu"

    monkeypatch.setattr(fabric_classifier.FabricClassifier, "_load_runtime", load_model)
    response = client.get("/api/model/status")
    payload = response.json()

    assert response.status_code == 200
    assert payload["model_loaded"] is True
    assert payload["available"] is True
    assert payload["model_status"] == "loaded"
    assert payload["status"] == "AVAILABLE"
    assert payload["classes"] == expected_classes


def test_batch_classification_report_includes_top_three_percentages(monkeypatch):
    from app.services import fabric_classifier

    classes = [
        "Cotton", "Denim", "Fleece", "Nylon", "Polyester",
        "Silk", "Terrycloth", "Viscose", "Wool",
    ]
    top_predictions = [
        {"class_name": "Nylon", "confidence": 0.6},
        {"class_name": "Polyester", "confidence": 0.2},
        {"class_name": "Cotton", "confidence": 0.1},
    ]

    class FakeClassifier:
        is_ready = True
        class_names = classes

        def health(self):
            return {"model_name": "EfficientNet-B0"}

        def predict(self, image):
            return {
                "success": True,
                "prediction": top_predictions[0],
                "top_predictions": top_predictions,
                "probabilities": {
                    "Cotton": 0.1,
                    "Denim": 0.02,
                    "Fleece": 0.01,
                    "Nylon": 0.6,
                    "Polyester": 0.2,
                    "Silk": 0.02,
                    "Terrycloth": 0.01,
                    "Viscose": 0.02,
                    "Wool": 0.02,
                },
            }

    monkeypatch.setattr(fabric_classifier, "get_fabric_classifier", lambda: FakeClassifier())
    image_buffer = io.BytesIO()
    Image.new("RGB", (224, 224), color="blue").save(image_buffer, format="JPEG")
    batch = type("Batch", (), {"fabric_type": "Cotton", "condition": "Good"})()

    report = algorithms.generate_classification_report(batch, image_bytes=image_buffer.getvalue())
    material = report["material_classification"]

    assert material["source"] == "MODEL"
    assert material["top_predictions"] == [
        {"class_name": "Nylon", "confidence_percent": 60.0},
        {"class_name": "Polyester", "confidence_percent": 20.0},
        {"class_name": "Cotton", "confidence_percent": 10.0},
    ]


def test_model_status_reports_load_failure_even_when_checkpoint_exists(monkeypatch):
    from app.services import fabric_classifier

    classifier = fabric_classifier.FabricClassifier(load_model=False)
    classifier.load_error = "ValueError: failed to load /models/private-checkpoint.pth"
    monkeypatch.setattr(fabric_classifier, "_classifier", classifier)
    monkeypatch.setattr(classifier, "checkpoint_exists", lambda: True)

    response = client.get("/api/model/status")
    payload = response.json()

    assert response.status_code == 200
    assert payload["checkpoint_available"] is True
    assert payload["model_loaded"] is False
    assert payload["available"] is False
    assert payload["model_status"] == "load_failed"
    assert payload["error"] == "Model initialization failed; see server logs"
    assert "/models/private-checkpoint.pth" not in response.text


def test_analyze_endpoint_returns_unified_material_and_garment_status():
    login_res = client.post("/api/auth/token", json={"username": "recycler", "password": "recycler123"})
    token = login_res.json()["access_token"]
    image = Image.new("RGB", (224, 224), color="blue")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="JPEG")

    response = client.post(
        "/api/analyze",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("fabric.jpg", image_bytes.getvalue(), "image/jpeg")},
        data={"condition": "Good", "quantity_kg": "1.0"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["prediction"]["class_name"] in {
        "Cotton", "Denim", "Fleece", "Nylon", "Polyester", "Silk", "Terrycloth", "Viscose", "Wool"
    }
    assert payload["garment_analysis"]["status"] == "MODEL_NOT_READY"
    assert payload["garment_analysis"]["category"] is None
    assert payload["waste_classification"]["source"] == "RULE_ENGINE"
    assert payload["recommendation"]["source"] == "RULE_ENGINE"


def test_fabric_prediction_endpoint_returns_model_output_or_explicit_not_ready(monkeypatch):
    login_res = client.post("/api/auth/token", json={"username": "recycler", "password": "recycler123"})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]

    image = Image.new("RGB", (224, 224), color="blue")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="JPEG")

    response = client.post(
        "/api/predict",
        headers={"Authorization": f"Bearer {token}"},
        files={"file": ("fabric.jpg", image_bytes.getvalue(), "image/jpeg")},
    )
    assert response.status_code == 200

    payload = response.json()
    if payload.get("error") == "MODEL_NOT_READY":
        assert payload["prediction"] is None
    else:
        assert payload["success"] is True
        expected_classes = {
            "Cotton", "Denim", "Fleece", "Nylon", "Polyester",
            "Silk", "Terrycloth", "Viscose", "Wool",
        }
        assert payload["prediction"]["class_name"] in {
            "Cotton", "Denim", "Fleece", "Nylon", "Polyester",
            "Silk", "Terrycloth", "Viscose", "Wool",
        }
        assert 0.0 <= payload["prediction"]["confidence"] <= 1.0
        assert set(payload["probabilities"]) == expected_classes

        monkeypatch.setattr(main_module.mongo, "get_mongo_db", lambda: None)
        model_status = client.get("/api/model/status").json()
        health_status = client.get("/health").json()
        assert model_status["model_loaded"] is True
        assert model_status["model_status"] == "loaded"
        assert model_status["available"] is True
        assert health_status["model_loaded"] is True
        assert health_status["device"] != "unloaded"
        assert health_status["num_classes"] == 9

def test_batch_creation_and_analysis():
    # Login as recycler
    login_res = client.post("/api/auth/token", json={"username": "recycler", "password": "recycler123"})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # Create batch
    batch_payload = {
        "fabric_type": "Silk",
        "source": "HighFashion Atelier",
        "quantity": 50.0,
        "color": "Emerald Green",
        "condition": "Excellent",
        "collection_date": "2026-07-24"
    }
    
    res_create = client.post("/api/batches", json=batch_payload, headers=headers)
    assert res_create.status_code == 200
    batch_data = res_create.json()
    batch_id = batch_data["id"]
    assert batch_data["status"] == "Registered"
    
    # Trigger image analysis (without image file, falling back to simulated extraction)
    res_analyze = client.post(f"/api/batches/{batch_id}/analyze", headers=headers)
    assert res_analyze.status_code == 200
    analyzed_data = res_analyze.json()
    
    assert analyzed_data["status"] == "Analyzed"
    assert analyzed_data["analysis"] is not None
    assert "overall_circularity_score" in analyzed_data["analysis"]
    assert analyzed_data["analysis"]["co2_savings"] > 0
    assert analyzed_data["analysis"]["water_savings"] > 0

def test_batch_classification_report_and_waste_report():
    # Login as recycler
    login_res = client.post("/api/auth/token", json={"username": "recycler", "password": "recycler123"})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Create a batch for classification workflow
    batch_payload = {
        "fabric_type": "Denim",
        "source": "Circular Loop Supply",
        "quantity": 75.0,
        "color": "Indigo",
        "condition": "Good",
        "collection_date": "2026-07-25"
    }

    res_create = client.post("/api/batches", json=batch_payload, headers=headers)
    assert res_create.status_code == 200
    batch_id = res_create.json()["id"]

    res_analyze = client.post(f"/api/batches/{batch_id}/analyze", headers=headers)
    assert res_analyze.status_code == 200
    analysis_payload = res_analyze.json()["analysis"]
    assert analysis_payload["classification_report"]["material_classification"]["predicted_fabric"]
    assert analysis_payload["classification_report"]["waste_category"] in {"Reusable", "Repairable", "Recyclable", "Upcyclable", "Compostable", "Hazardous Textile Waste"}

    res_report = client.get(f"/api/reports/waste-classification/{batch_id}", headers=headers)
    assert res_report.status_code == 200
    report_payload = res_report.json()
    assert report_payload["batch_id"] == batch_id
    assert report_payload["material_classification"]["predicted_fabric"]


def test_material_prediction_endpoint_returns_classification_report():
    login_res = client.post("/api/auth/token", json={"username": "recycler", "password": "recycler123"})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    payload = {
        "fabric_type": "Cotton",
        "condition": "Good",
        "quantity": 120.0,
        "source": "Pilot Collection",
        "color": "Blue",
        "damage": False,
        "contamination": False,
    }

    res = client.post("/api/predict/material", json=payload, headers=headers)
    assert res.status_code == 200
    report = res.json()
    assert report["waste_category"] in {"Reusable", "Repairable", "Recyclable", "Upcyclable", "Compostable", "Hazardous Textile Waste"}
    assert report["classification_report"]["material_classification"]["predicted_fabric"]


def test_rbac_restriction():
    # Login as manufacturer
    login_res = client.post("/api/auth/token", json={"username": "manufacturer", "password": "manufacturer123"})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}
    
    # Try to access admin users endpoint (should fail)
    res_users = client.get("/api/users", headers=headers)
    assert res_users.status_code == 403
