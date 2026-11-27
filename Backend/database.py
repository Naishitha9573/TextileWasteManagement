import os
import datetime
import ipaddress
import re
from urllib.parse import quote, quote_plus
from sqlalchemy.engine import make_url
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, ForeignKey, DateTime, func
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from sqlalchemy import Date, inspect, text

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# Primary database: PostgreSQL (requirement). A SQLite URL may be supplied
# EXPLICITLY via DATABASE_URL for lightweight development/test usage only.
raw_database_url = os.getenv("DATABASE_URL", "").strip()
if not raw_database_url:
    print("[DATABASE] configured=no")
    raise RuntimeError("DATABASE_URL must be supplied through the environment")


def normalize_database_url(url: str) -> str:
    parsed_url = make_url(url)
    if (
        parsed_url.drivername in {"postgres", "postgresql"}
        or parsed_url.drivername.startswith("postgresql+")
    ):
        parsed_url = parsed_url.set(drivername="postgresql+psycopg2")
    return parsed_url.render_as_string(hide_password=False)


def _is_external_postgres_host(host: str | None) -> bool:
    if not host:
        return False

    normalized_host = host.lower()
    if normalized_host in {"localhost", "host.docker.internal"} or normalized_host.endswith(".local"):
        return False

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." in host
    return address.is_global


def configure_database_url(url: str) -> str:
    normalized_url = normalize_database_url(url)
    parsed_url = make_url(normalized_url)
    if (
        parsed_url.drivername.startswith("postgresql")
        and "sslmode" not in parsed_url.query
        and _is_external_postgres_host(parsed_url.host)
    ):
        parsed_url = parsed_url.set(query={**parsed_url.query, "sslmode": "require"})
        return parsed_url.render_as_string(hide_password=False)
    return normalized_url


def _redact_database_error(message: str, url: str) -> str:
    parsed_url = make_url(url)
    sensitive_values = {
        value
        for value in (
            parsed_url.host,
            parsed_url.database,
            parsed_url.username,
            parsed_url.password,
        )
        if value
    }
    candidates = set()
    for value in sensitive_values:
        candidates.update((value, quote(value, safe=""), quote_plus(value, safe="")))
    for value in sorted(candidates, key=len, reverse=True):
        message = re.sub(re.escape(value), "[REDACTED]", message, flags=re.IGNORECASE)

    message = re.sub(
        r"(?i)(postgres(?:ql)?(?:\+\w+)?://)[^/\s@]+@",
        r"\1[REDACTED]@",
        message,
    )
    message = re.sub(
        r"(?i)(\b(?:password|passwd|pwd|sslpassword|token|secret)\s*[=:]\s*)"
        r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)(\b(?:host|hostname|database|dbname|user|username)\s*[=:]\s*)"
        r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)(server at\s+)(?:\"[^\"]+\"|\S+)(?:\s+\([^)]*\))?",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(
        r"(?i)(for user\s+)(?:\"[^\"]+\"|'[^']+'|\S+)",
        r"\1[REDACTED]",
        message,
    )
    message = re.sub(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", "[REDACTED]", message)
    message = re.sub(
        r"(?i)(?<![0-9a-f:])(?:[0-9a-f]{0,4}:){2,}[0-9a-f:]{0,}(?![0-9a-f:])",
        "[REDACTED]",
        message,
    )
    return message


DATABASE_URL = configure_database_url(raw_database_url)


def _database_target(url: str) -> dict[str, str]:
    parsed = make_url(url)
    return {
        "driver": parsed.drivername,
        "sslmode": str(parsed.query.get("sslmode", "not_set")),
    }


database_target = _database_target(DATABASE_URL)
print(
    "[DATABASE] configured=yes "
    f"driver={database_target['driver']} sslmode={database_target['sslmode']}",
    flush=True,
)
MONGODB_URL = os.getenv(
    "MONGODB_URL",
    "mongodb://localhost:27017/textile_intelligence"
)

_IS_SQLITE = DATABASE_URL.startswith("sqlite")

if _IS_SQLITE:
    engine = create_engine(
        DATABASE_URL,
        connect_args={"check_same_thread": False},
    )
else:
    try:
        engine = create_engine(
            DATABASE_URL,
            pool_pre_ping=True,
            pool_size=5,
            max_overflow=5,
            pool_timeout=30,
            pool_recycle=1800,
        )
        with engine.connect() as conn:
            pass
    except Exception as exc:
        original_exception = getattr(exc, "orig", None) or exc.__cause__ or exc
        sqlstate = (
            getattr(original_exception, "sqlstate", None)
            or getattr(original_exception, "pgcode", None)
            or "unavailable"
        )
        print(
            "[DATABASE] connection_failed "
            f"driver={database_target['driver']} "
            f"sslmode={database_target['sslmode']} "
            f"exception_type={type(exc).__name__} "
            f"cause_type={type(original_exception).__name__} "
            f"sqlstate={sqlstate} "
            f"detail={_redact_database_error(str(original_exception), DATABASE_URL)}",
            flush=True,
        )
        raise RuntimeError(
            "Cannot connect to the primary PostgreSQL database "
            "provided by DATABASE_URL. Check that the server is running and that "
            "DATABASE_URL is correct. The application intentionally does NOT "
            "fall back to SQLite silently. To use SQLite explicitly (dev/test "
            "only), set DATABASE_URL=sqlite:///./textile_waste.db"
        ) from exc

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True, nullable=False)
    email = Column(String, unique=True, index=True, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(String, nullable=False)  # Recycling Facility Operator, Sustainability Manager, Textile Manufacturer, Administrator
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    batches = relationship("WasteBatch", back_populates="creator")
    notifications = relationship("Notification", back_populates="user")
class WasteBatch(Base):
    __tablename__ = "waste_batches"
    id = Column(Integer, primary_key=True, index=True)
    fabric_type = Column(String, nullable=False)  # Cotton, Polyester, Wool, Silk, Linen, Denim, Nylon, Rayon, Acrylic, Mixed Fabrics
    source = Column(String, nullable=False)
    quantity = Column(Float, nullable=False)  # in kg
    color = Column(String, nullable=False)
    condition = Column(String, nullable=False)  # Excellent, Good, Fair, Poor, Contaminated
    collection_date = Column(Date, nullable=False)
    unit = Column(String, default="kg")
    manufacturer = Column(String, nullable=True)
    location = Column(String, nullable=True)
    batch_identifier = Column(String, unique=True, nullable=True, index=True)
    updated_at = Column(DateTime, default=datetime.datetime.utcnow, onupdate=datetime.datetime.utcnow)
    status = Column(String, default="Registered")  # Registered, Analyzed, Processed
    waste_category = Column(String, nullable=True)
    notes = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    user_id = Column(Integer, ForeignKey("users.id"))
    creator = relationship("User", back_populates="batches")
    analysis = relationship("AnalysisResult", back_populates="batch", uselist=False, cascade="all, delete-orphan")
class AnalysisResult(Base):
    __tablename__ = "analysis_results"
    id = Column(Integer, primary_key=True, index=True)
    batch_id = Column(Integer, ForeignKey("waste_batches.id"), unique=True)
    fabric_texture = Column(String)  # Soft, Coarse, Knit, Woven
    fabric_pattern = Column(String)  # Solid, Striped, Patterned
    fabric_color = Column(String)  # Color name / hex code
    damage_detected = Column(Boolean, default=False)
    contamination_detected = Column(Boolean, default=False)
    
    # Scores
    recyclability_score = Column(Float)
    reuse_score = Column(Float)
    sustainability_score = Column(Float)
    material_recovery_score = Column(Float)
    overall_circularity_score = Column(Float)
    circularity_category = Column(String)  # Excellent Recovery Potential, High, Moderate, Limited, Disposal Recommended
    
    # Recommendations
    recycling_strategy = Column(String)  # Mechanical Recycling, Chemical Recycling, Fabric Reuse, etc.
    
    # Environmental Impacts
    co2_savings = Column(Float)  # kg CO2
    water_savings = Column(Float)  # Liters
    landfill_reduction = Column(Float)  # kg

    # ML prediction metadata (optional — populated when model inference runs)
    predicted_material = Column(String, nullable=True)
    material_confidence = Column(Float, nullable=True)
    confidence_status = Column(String, nullable=True)
    model_version = Column(String, nullable=True)
    manual_review_required = Column(Boolean, default=False)
    prediction_source = Column(String, nullable=True)  # MODEL, MANUAL_HINT, RULE_ENGINE
    
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    batch = relationship("WasteBatch", back_populates="analysis")
class Notification(Base):
    __tablename__ = "notifications"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True)  # Nullable means broadcast
    type = Column(String, nullable=False)  # collection, opportunity, milestone, warning, announcement
    message = Column(String, nullable=False)
    is_read = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)
    user = relationship("User", back_populates="notifications")
def _ensure_inventory_columns():
    with engine.begin() as conn:
        inspector = inspect(conn)
        if inspector.has_table("waste_batches"):
            columns = {col["name"] for col in inspector.get_columns("waste_batches")}
            if "waste_category" not in columns:
                conn.execute(text("ALTER TABLE waste_batches ADD COLUMN waste_category VARCHAR"))
            if "notes" not in columns:
                conn.execute(text("ALTER TABLE waste_batches ADD COLUMN notes VARCHAR"))
        if inspector.has_table("analysis_results"):
            columns = {col["name"] for col in inspector.get_columns("analysis_results")}
            ml_cols = {
                "predicted_material": "VARCHAR",
                "material_confidence": "FLOAT",
                "confidence_status": "VARCHAR",
                "model_version": "VARCHAR",
                "manual_review_required": "BOOLEAN DEFAULT FALSE",
                "prediction_source": "VARCHAR",
            }
            for col_name, col_type in ml_cols.items():
                if col_name not in columns:
                    conn.execute(text(f"ALTER TABLE analysis_results ADD COLUMN {col_name} {col_type}"))


def init_db():
    Base.metadata.create_all(bind=engine)
    _ensure_inventory_columns()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
