import faulthandler
faulthandler.enable()

print("[BOOT] Python fault handler enabled", flush=True)

print("[BOOT] importing standard and FastAPI dependencies...", flush=True)
import os
import datetime 
import traceback
from typing import List, Optional
from types import SimpleNamespace
from fastapi import FastAPI, Depends, HTTPException, status, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from sqlalchemy.orm import Session
from sqlalchemy import func, inspect as sqlalchemy_inspect, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
print("[BOOT] standard and FastAPI dependencies imported", flush=True)

# Local imports
print("[BOOT] importing database...", flush=True)
import database
print("[BOOT] database imported", flush=True)
print("[BOOT] importing schemas...", flush=True)
import schemas
print("[BOOT] schemas imported", flush=True)
print("[BOOT] importing auth...", flush=True)
import auth
print("[BOOT] auth imported", flush=True)
print("[BOOT] importing algorithms...", flush=True)
import algorithms
print("[BOOT] algorithms imported", flush=True)
print("[BOOT] importing reports...", flush=True)
import reports
print("[BOOT] reports imported", flush=True)
print("[BOOT] importing mongo...", flush=True)
import mongo
print("[BOOT] mongo imported", flush=True)
print("[BOOT] importing database and authentication symbols...", flush=True)
from database import get_db, init_db, User, WasteBatch, AnalysisResult, Notification
from auth import get_current_user, RoleChecker, get_password_hash, verify_password, create_access_token
print("[BOOT] database and authentication symbols imported", flush=True)
print("[BOOT] importing inventory...", flush=True)
import inventory
print("[BOOT] inventory imported", flush=True)
print("[BOOT] importing SustainabilityService...", flush=True)
from app.services.sustainability_service import SustainabilityService
print("[BOOT] SustainabilityService imported", flush=True)
print("[BOOT] importing ai_router...", flush=True)
from app.api.ai_routes import router as ai_router
print("[BOOT] ai_router imported", flush=True)

print("[BOOT] importing upload validator...", flush=True)
from app.core.upload_validator import validate_uploaded_image
print("[BOOT] upload validator imported", flush=True)
print("[BOOT] importing get_fabric_classifier...", flush=True)
from app.services.fabric_classifier import get_fabric_classifier
print("[BOOT] get_fabric_classifier imported", flush=True)
print("[BOOT] importing get_waste_classifier...", flush=True)
from app.services.waste_classifier import WasteModelNotReadyError, get_waste_classifier
print("[BOOT] get_waste_classifier imported", flush=True)

print("[BOOT] creating FastAPI app...", flush=True)
app = FastAPI(title="Textile Waste Intelligence Platform API")
print("[BOOT] FastAPI app created", flush=True)
sustainability_service = SustainabilityService()

cors_origins_env = os.getenv("CORS_ORIGINS", "")
default_cors_origins = [
    "https://textile-waste-psi.vercel.app",
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
    "http://127.0.0.1:3000",
]
configured_cors_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
origins = list(dict.fromkeys(default_cors_origins + configured_cors_origins))

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include inventory router
print("[BOOT] including inventory and AI routers...", flush=True)
app.include_router(inventory.router)
app.include_router(ai_router)
print("[BOOT] inventory and AI routers included", flush=True)
print("[BOOT] importing datasets_router...", flush=True)
import datasets_router
print("[BOOT] datasets_router imported", flush=True)
app.include_router(datasets_router.router)
print("[BOOT] datasets router included", flush=True)
from database import init_db

@app.on_event("startup")
def startup():
    print("[STARTUP] beginning startup...", flush=True)
    print("[STARTUP] Starting database initialization...", flush=True)
    init_db()
    print("[STARTUP] Database initialization completed.", flush=True)

    # Render Free has only 512 MB RAM; load EfficientNet lazily on inference.
    print("[STARTUP] Fabric classifier deferred until an inference request.", flush=True)

    # Initialize MongoDB connection as secondary database
    print("[STARTUP] Initializing MongoDB...", flush=True)
    try:
        mongo.init_mongo()
        print("[STARTUP] MongoDB initialization completed.", flush=True)
    except Exception as e:
        print(f"MongoDB startup connection failed: {e}")

    # Seed default users if they do not exist
    print("[STARTUP] Starting database user initialization/seeding...", flush=True)
    db = next(get_db())
    try:
        users_count = db.query(User).count()
        if users_count == 0:
            # Create default roles
            default_users = [
                ("admin", "admin@textilewaste.org", "admin123", "Administrator"),
                ("recycler", "operator@recyclingfacility.com", "recycler123", "Recycling Facility Operator"),
                ("sustainability", "manager@sustainability.org", "sustainability123", "Sustainability Manager"),
                ("manufacturer", "waste@textilemanufacturer.com", "manufacturer123", "Textile Manufacturer"),
            ]
            for username, email, password, role in default_users:
                hashed = get_password_hash(password)
                user = User(username=username, email=email, hashed_password=hashed, role=role)
                db.add(user)
            db.commit()
            
            # Demo data is opt-in; default startup must not fabricate inventory.
            if os.getenv("SEED_DEMO_DATA", "false").lower() == "true":
                seed_batches(db)
                seed_notifications(db)
                print("Database seeded with explicitly requested demo data.")
            else:
                print("Database initialized without demo inventory or notifications.")
    except Exception as e:
        print(f"Error seeding database: {e}")
    finally:
        db.close()
        print("[STARTUP] Database user initialization/seeding completed.", flush=True)
    print("[STARTUP] Startup completed successfully.", flush=True)
def seed_batches(db: Session):
    # Fetch recycler user to associate batches
    recycler = db.query(User).filter(User.username == "recycler").first()
    manufacturer = db.query(User).filter(User.username == "manufacturer").first()
    
    u_id = recycler.id if recycler else 1
    m_id = manufacturer.id if manufacturer else 2
    
    sample_data = [
        # fabric_type, source, quantity, color, condition, collection_date, user_id, status
        ("Cotton", "EcoThread Garments", 180.0, "Crimson Red", "Excellent", "2026-07-20", m_id, "Analyzed"),
        ("Polyester", "PolyWeave Textiles", 340.0, "Navy Blue", "Poor", "2026-07-21", u_id, "Analyzed"),
        ("Wool", "Highland Shearers", 75.0, "Cream White", "Good", "2026-07-22", u_id, "Analyzed"),
        ("Denim", "Indigo Denim Inc", 250.0, "Dark Denim", "Fair", "2026-07-23", m_id, "Analyzed"),
        ("Mixed Fabrics", "Consumer Drop-off Box", 110.0, "Multi-color", "Contaminated", "2026-07-23", u_id, "Analyzed"),
        ("Linen", "FlaxFields Clothing", 90.0, "Natural Beige", "Good", "2026-07-24", m_id, "Registered")
    ]
    
    for fabric_type, source, qty, color, cond, col_date, user, status in sample_data:
        batch = WasteBatch(
            fabric_type=fabric_type,
            source=source,
            quantity=qty,
            color=color,
            condition=cond,
            collection_date=col_date,
            status=status,
            user_id=user
        )
        db.add(batch)
        db.commit()
        db.refresh(batch)
        
        # If status is Analyzed, compute and insert analysis result
        if status == "Analyzed":
            # Extract features simulated
            features = {
                "fabric_texture": "Smooth / Soft" if fabric_type in ["Cotton", "Silk", "Linen"] else ("Coarse / Woven" if fabric_type == "Denim" else "Fine Fiber"),
                "fabric_pattern": "Solid Color" if fabric_type != "Mixed Fabrics" else "Melange",
                "fabric_color": color,
                "damage_detected": cond in ["Poor", "Contaminated"],
                "contamination_detected": cond == "Contaminated"
            }
            
            comp_q = algorithms.get_composition_and_quality(fabric_type, cond)
            w_cat = algorithms.get_waste_classification(cond, features["damage_detected"], features["contamination_detected"])
            recs = algorithms.get_recycling_recommendations(fabric_type, w_cat)
            scores = algorithms.calculate_scores(fabric_type, cond, w_cat, features["damage_detected"], features["contamination_detected"])
            env_impacts = algorithms.calculate_environmental_impact(fabric_type, qty, w_cat)
            
            analysis = AnalysisResult(
                batch_id=batch.id,
                fabric_texture=features["fabric_texture"],
                fabric_pattern=features["fabric_pattern"],
                fabric_color=features["fabric_color"],
                damage_detected=features["damage_detected"],
                contamination_detected=features["contamination_detected"],
                recyclability_score=scores["recyclability_score"],
                reuse_score=scores["reuse_score"],
                sustainability_score=scores["sustainability_score"],
                material_recovery_score=scores["material_recovery_score"],
                overall_circularity_score=scores["overall_circularity_score"],
                circularity_category=scores["circularity_category"],
                recycling_strategy=f"{recs['strategy']}: {recs['options']}",
                co2_savings=env_impacts["co2_savings"],
                water_savings=env_impacts["water_savings"],
                landfill_reduction=env_impacts["landfill_reduction"]
            )
            db.add(analysis)
            db.commit()
def seed_notifications(db: Session):
    notifications = [
        ("warning", "High-contamination warning: Batch #5 contains chemical pollutants, sorting required."),
        ("milestone", "Sustainability Milestone: Diversion rate has exceeded 80% this week!"),
        ("collection", "New collection schedule: 120 kg Linen registered by FlaxFields Clothing."),
        ("opportunity", "Upcycling opportunity: Cotton batch #1 matches requirements for local repair boutique.")
    ]
    for n_type, msg in notifications:
        notif = Notification(type=n_type, message=msg)
        db.add(notif)
    db.commit()
# --- AUTHENTICATION ENDPOINTS ---
@app.post("/api/auth/register", response_model=schemas.UserResponse)
def register(user_in: schemas.UserCreate, db: Session = Depends(get_db)):
    dialect = getattr(getattr(getattr(db, "bind", None), "dialect", None), "name", "unknown")
    print(f"[AUTH] registration started dialect={dialect}", flush=True)
    try:
        try:
            columns = [column["name"] for column in sqlalchemy_inspect(db.bind).get_columns("users")]
            print(f"[AUTH] users table columns={columns}", flush=True)
        except SQLAlchemyError as exc:
            print(f"[AUTH] users schema inspection failed type={type(exc).__name__}", flush=True)

        db_user = db.query(User).filter(User.username == user_in.username).first()
        print(f"[AUTH] username existence check result={db_user is not None}", flush=True)
        if db_user:
            raise HTTPException(status_code=400, detail="Username already registered")

        db_email = db.query(User).filter(User.email == user_in.email).first()
        print(f"[AUTH] email existence check result={db_email is not None}", flush=True)
        if db_email:
            raise HTTPException(status_code=400, detail="Email already registered")

        hashed = get_password_hash(user_in.password)
        user = User(
            username=user_in.username,
            email=user_in.email,
            hashed_password=hashed,
            role=user_in.role
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        print("[AUTH] registration commit succeeded", flush=True)
    except IntegrityError as exc:
        db.rollback()
        message = str(exc).splitlines()[0][:240]
        print(f"[AUTH] registration integrity error type={type(exc).__name__} message={message}", flush=True)
        if "unique" in message.lower() or "duplicate" in message.lower():
            raise HTTPException(status_code=409, detail="Username or email is already registered") from exc
        raise HTTPException(status_code=400, detail="Registration data violates a database constraint") from exc
    except SQLAlchemyError as exc:
        db.rollback()
        message = str(exc).splitlines()[0][:240]
        print(f"[AUTH] registration database error type={type(exc).__name__} message={message}", flush=True)
        raise HTTPException(status_code=503, detail="Unable to create account right now") from exc
    return user
@app.post("/api/auth/token", response_model=schemas.Token)
def login(form_data: schemas.UserLogin, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == form_data.username).first()
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user.username, "role": user.role})
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "role": user.role,
        "username": user.username
    }
@app.post("/api/auth/oauth-mock", response_model=schemas.Token)
def oauth_mock(provider_data: dict, db: Session = Depends(get_db)):
    # Simulates OAuth2 (Google/GitHub) callback
    email = provider_data.get("email")
    name = provider_data.get("name", "oauth_user")
    if not email:
        raise HTTPException(status_code=400, detail="OAuth email not provided")
        
    # Check if user exists, otherwise create
    user = db.query(User).filter(User.email == email).first()
    if not user:
        username = email.split("@")[0]
        # Append some random characters to avoid collision
        counter = 1
        original_username = username
        while db.query(User).filter(User.username == username).first():
            username = f"{original_username}{counter}"
            counter += 1
            
        hashed = get_password_hash("OAuthMockPasswordSecure123")
        user = User(
            username=username,
            email=email,
            hashed_password=hashed,
            role="Recycling Facility Operator"  # Default role
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        
    access_token = create_access_token(data={"sub": user.username, "role": user.role})
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "role": user.role,
        "username": user.username
    }
@app.get("/api/auth/me", response_model=schemas.UserResponse)
def get_me(current_user: User = Depends(get_current_user)):
    return current_user
# --- WASTE INVENTORY ENDPOINTS ---
@app.get("/api/batches", response_model=List[schemas.WasteBatchResponse])
def list_batches(
    status: Optional[str] = None, 
    fabric_type: Optional[str] = None, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    query = db.query(WasteBatch)
    
    # Filter based on role: Textile Manufacturers only view their own registered batches
    if current_user.role == "Textile Manufacturer":
        query = query.filter(WasteBatch.user_id == current_user.id)
        
    if status:
        query = query.filter(WasteBatch.status == status)
    if fabric_type:
        query = query.filter(WasteBatch.fabric_type == fabric_type)
        
    return query.order_by(WasteBatch.id.desc()).all()
@app.post("/api/batches", response_model=schemas.WasteBatchResponse)
def create_batch(
    batch_in: schemas.WasteBatchCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    # Only Recyclers, Manufacturers, and Admins can create batches
    if current_user.role not in ["Recycling Facility Operator", "Textile Manufacturer", "Administrator"]:
        raise HTTPException(status_code=403, detail="Not authorized to log inventory batches")

    print(
        f"[BATCH REQUEST] material={batch_in.fabric_type} quantity={batch_in.quantity} "
        f"source={batch_in.source} condition={batch_in.condition}"
    )
        
    batch = WasteBatch(
        fabric_type=batch_in.fabric_type,
        source=batch_in.source,
        quantity=batch_in.quantity,
        color=batch_in.color,
        condition=batch_in.condition,
        collection_date=batch_in.collection_date,
        status="Registered",
        user_id=current_user.id
    )
    db.add(batch)
    try:
        db.commit()
    except Exception as exc:
        db.rollback()
        print(f"[BATCH SAVE] database=ERROR commit=FAILED error={exc}")
        raise HTTPException(status_code=503, detail="Unable to save batch. Please check database connection.") from exc
    db.refresh(batch)
    print(f"[BATCH SAVE] database=OK commit=SUCCESS batch_id={batch.id}")
    
    # Add a notification
    notif = Notification(
        type="collection",
        message=f"New Batch #{batch.id} registered: {batch.quantity}kg of {batch.fabric_type} from {batch.source}."
    )
    db.add(notif)
    db.commit()
    
    return batch
@app.get("/api/batches/{id}", response_model=schemas.WasteBatchResponse)
def get_batch(id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    batch = db.query(WasteBatch).filter(WasteBatch.id == id).first()
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")
        
    # Check permissions
    if current_user.role == "Textile Manufacturer" and batch.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied to other manufacturer batches")
        
    return batch
@app.put("/api/batches/{id}", response_model=schemas.WasteBatchResponse)
def update_batch(
    id: int, 
    batch_in: schemas.WasteBatchUpdate, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    batch = db.query(WasteBatch).filter(WasteBatch.id == id).first()
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")
        
    if current_user.role == "Textile Manufacturer" and batch.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    for field, value in batch_in.dict(exclude_unset=True).items():
        setattr(batch, field, value)
        
    db.commit()
    db.refresh(batch)
    return batch
@app.delete("/api/batches/{id}")
def delete_batch(id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    batch = db.query(WasteBatch).filter(WasteBatch.id == id).first()
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")
        
    if current_user.role == "Textile Manufacturer" and batch.user_id != current_user.id:
        raise HTTPException(status_code=403, detail="Access denied")
        
    db.delete(batch)
    db.commit()
    return {"message": f"Batch {id} deleted successfully"}
# --- IMAGE ANALYSIS & MACHINE LEARNING CLASSIFICATION ---
@app.post("/api/analyze")
async def standalone_analyze_image(
    file: UploadFile = File(...),
    fabric_type_hint: Optional[str] = Form("Mixed Fabrics"),
    condition: Optional[str] = Form("Good"),
    quantity_kg: Optional[float] = Form(None),
    current_user: User = Depends(get_current_user),
):
    image_bytes = await file.read()
    valid, err_msg = validate_uploaded_image(image_bytes, file.filename, file.content_type)
    if not valid:
        raise HTTPException(status_code=400, detail=err_msg)

    print("[ANALYSIS] importing legacy unified analysis pipeline...", flush=True)
    from app.ai.inference_service import run_unified_analysis
    print("[ANALYSIS] legacy unified analysis pipeline imported", flush=True)
    result = run_unified_analysis(
        image_bytes=image_bytes,
        filename=file.filename,
        fabric_type_hint=fabric_type_hint or "Mixed Fabrics",
        condition=condition or "Good",
        quantity_kg=quantity_kg,
    )
    return result


@app.get("/api/deepfashion/status")
def deepfashion_status(current_user: User = Depends(get_current_user)):
    from app.ai.deepfashion_service import get_deepfashion_status

    return get_deepfashion_status()


@app.post("/api/sustainability/analyze")
def analyze_sustainability(payload: schemas.MaterialPredictionRequest, current_user: User = Depends(get_current_user)):
    """Calculate factor-backed sustainability estimates for an explicit material and quantity."""
    result = sustainability_service.analyze_material(
        material=payload.fabric_type,
        condition=payload.condition,
        quantity=payload.quantity,
    )
    impact = result["environmental_impact"]
    return {
        "success": True,
        "material": payload.fabric_type,
        "quantity_kg": payload.quantity,
        "estimated_co2_kg": impact.get("co2_savings"),
        "estimated_water_liters": impact.get("water_savings"),
        "co2_factor": impact.get("co2_factor"),
        "water_factor": impact.get("water_factor"),
        "factor_status": impact.get("factor_status"),
        "methodology": impact.get("methodology"),
        "environmental_impact": impact.get("environmental_impact") or impact,
        "source": "CONFIGURED_ESTIMATE",
    }


@app.post("/api/waste/predict")
async def predict_waste_category(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    image_bytes = await file.read()
    valid, err_msg = validate_uploaded_image(image_bytes, file.filename, file.content_type)
    if not valid:
        raise HTTPException(status_code=400, detail=err_msg)
    try:
        from io import BytesIO
        from PIL import Image

        result = get_waste_classifier().predict(Image.open(BytesIO(image_bytes)))
        return result
    except WasteModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Unable to classify image: {exc}") from exc


@app.post("/api/batches/{id}/analyze")
async def analyze_batch_image(
    id: int,
    file: Optional[UploadFile] = File(None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    batch = db.query(WasteBatch).filter(WasteBatch.id == id).first()
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")

    image_bytes = None
    filename = "simulated_upload.png"
    if file:
        image_bytes = await file.read()
        filename = file.filename
        valid, err_msg = validate_uploaded_image(image_bytes, filename, file.content_type)
        if not valid:
            raise HTTPException(status_code=400, detail=err_msg)
        
    # 1. Computer Vision Image Analysis
    cv_features = algorithms.analyze_image(image_bytes, filename)
    
    classification_report = algorithms.generate_classification_report(
        batch=batch,
        image_bytes=image_bytes,
        filename=filename,
        cv_features=cv_features,
    )

    # Keep model output separate from the user-entered batch hint.
    material_for_analysis = "UNKNOWN / UNSUPPORTED"
    mat_cls = classification_report.get("material_classification", {})
    if mat_cls.get("source") == "MODEL" and mat_cls.get("predicted_fabric"):
        material_for_analysis = mat_cls["predicted_fabric"]
    elif image_bytes is None and batch.fabric_type:
        material_for_analysis = batch.fabric_type

    sustainability_result = sustainability_service.analyze_material(
        material=material_for_analysis,
        condition=batch.condition,
        quantity=batch.quantity,
        material_confidence=float(mat_cls.get("confidence") or 0.0) / 100.0,
        condition_confidence=1.0,
    )
    w_category = sustainability_result["waste_category"]

    recs = algorithms.get_recycling_recommendations(material_for_analysis, w_category)
    scores = algorithms.calculate_scores(
        material_for_analysis,
        batch.condition,
        w_category,
        False,
        False,
    )
    env_impacts = algorithms.calculate_environmental_impact(material_for_analysis, batch.quantity, w_category)
    batch.waste_category = w_category
    
    # Create or update AnalysisResult
    analysis = db.query(AnalysisResult).filter(AnalysisResult.batch_id == batch.id).first()
    if not analysis:
        analysis = AnalysisResult(batch_id=batch.id)
        
    analysis.fabric_texture = cv_features["fabric_texture"]
    analysis.fabric_pattern = cv_features["fabric_pattern"]
    analysis.fabric_color = cv_features["fabric_color"]

    analysis.predicted_material = mat_cls.get("predicted_fabric")
    analysis.material_confidence = mat_cls.get("confidence")
    analysis.confidence_status = mat_cls.get("confidence_status") or (
        "MANUAL_REVIEW_REQUIRED" if mat_cls.get("low_confidence") else None
    )
    analysis.model_version = mat_cls.get("model_version")
    analysis.manual_review_required = bool(mat_cls.get("low_confidence") or mat_cls.get("manual_review_required"))
    analysis.prediction_source = mat_cls.get("source")
    
    # Save scores
    analysis.recyclability_score = scores["recyclability_score"]
    analysis.reuse_score = scores["reuse_score"]
    analysis.sustainability_score = scores["sustainability_score"]
    analysis.material_recovery_score = scores["material_recovery_score"]
    analysis.overall_circularity_score = scores["overall_circularity_score"]
    analysis.circularity_category = scores["circularity_category"]
    analysis.recycling_strategy = f"{recs['strategy']}: {recs['options']}"
    analysis.co2_savings = env_impacts["co2_savings"]
    analysis.water_savings = env_impacts["water_savings"]
    analysis.landfill_reduction = env_impacts["landfill_reduction"]
    
    # Update batch status
    batch.status = "Analyzed"
    
    # Store classification report alongside analysis response for API consumers
    analysis_result_payload = {
        "classification_report": classification_report,
        "recycling_strategy": recs["strategy"],
        "recycling_options": recs["options"],
        "sustainability_summary": sustainability_result,
    }

    db.add(analysis)
    db.commit()
    
    # Add relevant notifications
    if mat_cls.get("low_confidence"):
        notif = Notification(
            type="warning",
            message=f"Low-confidence material prediction for Batch #{batch.id} ({mat_cls.get('confidence') or 0}%). Manual inspection recommended."
        )
        db.add(notif)
        
    if scores["overall_circularity_score"] >= 85:
        notif = Notification(
            type="opportunity",
            message=f"Opportunity Alert: Batch #{batch.id} has EXCELLENT recovery potential ({scores['overall_circularity_score']}%). Directing to Premium Recyclers."
        )
        db.add(notif)
        
    db.commit()
    db.refresh(batch)
    analysis_payload = {
        "classification_report": classification_report,
        "recycling_strategy": recs["strategy"],
        "recycling_options": recs["options"],
        "sustainability_summary": sustainability_result,
    }
    response_payload = {
        "id": batch.id,
        "fabric_type": batch.fabric_type,
        "source": batch.source,
        "quantity": batch.quantity,
        "color": batch.color,
        "condition": batch.condition,
        "collection_date": batch.collection_date,
        "status": batch.status,
        "created_at": batch.created_at,
        "user_id": batch.user_id,
        "analysis": {
            "id": analysis.id,
            "batch_id": analysis.batch_id,
            "fabric_texture": analysis.fabric_texture,
            "fabric_pattern": analysis.fabric_pattern,
            "fabric_color": analysis.fabric_color,
            "color_name": cv_features.get("color_name", "Unknown"),
            "color_hex": cv_features.get("color_hex"),
            "color_confidence": cv_features.get("color_confidence", 0.0),
            "condition_status": "USER_PROVIDED" if batch.condition else "UNKNOWN",
            "condition_source": "USER_PROVIDED" if batch.condition else "UNKNOWN",
            "recyclability_score": analysis.recyclability_score,
            "reuse_score": analysis.reuse_score,
            "sustainability_score": analysis.sustainability_score,
            "material_recovery_score": analysis.material_recovery_score,
            "overall_circularity_score": analysis.overall_circularity_score,
            "circularity_category": analysis.circularity_category,
            "recycling_strategy": analysis.recycling_strategy,
            "co2_savings": analysis.co2_savings,
            "water_savings": analysis.water_savings,
            "co2_factor": env_impacts.get("co2_factor"),
            "water_factor": env_impacts.get("water_factor"),
            "factor_status": env_impacts.get("factor_status"),
            "methodology": env_impacts.get("methodology"),
            "environmental_impact": env_impacts.get("environmental_impact") or env_impacts,
            "landfill_reduction": analysis.landfill_reduction,
            "created_at": analysis.created_at,
            **analysis_payload,
        },
    }
    return response_payload
@app.post("/api/predict/material")
def predict_material(payload: schemas.MaterialPredictionRequest, current_user: User = Depends(get_current_user)):
    batch = SimpleNamespace(
        id=0,
        fabric_type=payload.fabric_type,
        condition=payload.condition,
        quantity=payload.quantity,
        source=payload.source or "Manual prediction",
        color=payload.color or "",
    )

    cv_features = {
        "fabric_texture": "Smooth / Soft" if payload.fabric_type in ["Cotton", "Silk", "Linen"] else "Coarse / Woven",
        "fabric_pattern": "Solid Color",
        "fabric_color": payload.color or "Neutral",
    }

    classification_report = algorithms.generate_classification_report(
        batch=batch,
        image_bytes=None,
        filename=f"{payload.fabric_type}.png",
        cv_features=cv_features,
    )
    sustainability_result = sustainability_service.analyze_material(
        material=payload.fabric_type,
        condition=payload.condition,
        quantity=payload.quantity,
        damage=False,
        contamination=False,
    )

    return {
        "material": payload.fabric_type,
        "condition": payload.condition,
        "quantity": payload.quantity,
        "waste_category": sustainability_result["waste_category"],
        "classification_report": classification_report,
        "recommendation": sustainability_result["recommendation"],
        "scores": sustainability_result["scores"],
        "environmental_impact": sustainability_result["environmental_impact"],
        "confidence": classification_report["material_classification"]["confidence"],
    }

# --- NOTIFICATION ENDPOINTS ---
@app.get("/api/notifications", response_model=List[schemas.NotificationResponse])
def get_notifications(
    unread_only: bool = False, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    query = db.query(Notification).filter(
        (Notification.user_id == current_user.id) | (Notification.user_id == None)
    )
    if unread_only:
        query = query.filter(Notification.is_read == False)
    return query.order_by(Notification.id.desc()).all()
@app.put("/api/notifications/{id}/read")
def read_notification(id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    notif = db.query(Notification).filter(Notification.id == id).first()
    if not notif:
        raise HTTPException(status_code=404, detail="Notification not found")
        
    notif.is_read = True
    db.commit()
    return {"status": "success"}
# --- CLASSIFICATION REPORT ENDPOINTS ---
@app.get("/api/reports/waste-classification/{id}")
def waste_classification_report(id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    batch = db.query(WasteBatch).filter(WasteBatch.id == id).first()
    if not batch:
        raise HTTPException(status_code=404, detail="Batch not found")
    analysis = db.query(AnalysisResult).filter(AnalysisResult.batch_id == batch.id).first()
    if not analysis:
        raise HTTPException(status_code=404, detail="Classification report not available")

    classification_report = algorithms.generate_classification_report(
        batch=batch,
        image_bytes=None,
        filename=f"batch-{batch.id}.png",
        cv_features={
            "fabric_texture": analysis.fabric_texture,
            "fabric_pattern": analysis.fabric_pattern,
            "fabric_color": analysis.fabric_color,
        },
    )

    return {
        "batch_id": batch.id,
        "fabric_type": batch.fabric_type,
        "status": batch.status,
        "material_classification": classification_report["material_classification"],
        "waste_category": classification_report["waste_category"],
        "recyclability_assessment": classification_report["recyclability_assessment"],
        "processing_notes": classification_report["processing_notes"],
    }

# --- ANALYTICS & DASHBOARD ENDPOINTS ---
@app.get("/api/analytics/recycler", response_model=schemas.RecyclerAnalytics)
def get_recycler_analytics(
    current_user: User = Depends(auth.get_current_user), 
    db: Session = Depends(get_db)
):
    # Requires Recycler or Admin
    if current_user.role not in ["Recycling Facility Operator", "Administrator", "Sustainability Manager"]:
        raise HTTPException(status_code=403, detail="Access denied")
        
    total_batches = db.query(WasteBatch).count()
    total_qty = db.query(func.sum(WasteBatch.quantity)).scalar() or 0.0
    recycled_count = db.query(WasteBatch).filter(WasteBatch.status == "Processed").count()
    processed_count = db.query(WasteBatch).filter(WasteBatch.status == "Analyzed").count()
    
    # Calculate category distributions
    categories = db.query(AnalysisResult.circularity_category, func.count(AnalysisResult.id))\
                   .group_by(AnalysisResult.circularity_category).all()
    cat_dist = {cat or "Unanalyzed": count for cat, count in categories}
    
    # Fabric distributions
    fabrics = db.query(WasteBatch.fabric_type, func.count(WasteBatch.id)).group_by(WasteBatch.fabric_type).all()
    fab_dist = {fab: count for fab, count in fabrics}
    
    # Recovery Stats
    recycled_weight = db.query(func.sum(WasteBatch.quantity)).filter(WasteBatch.status.in_(["Analyzed", "Processed"])).scalar() or 0.0
    
    recovery_stats = {
        "registered_qty": total_qty,
        "processed_qty": recycled_weight,
        "diverted_percentage": (recycled_weight / total_qty * 100) if total_qty > 0 else 0.0
    }
    
    return {
        "total_batches": total_batches,
        "total_quantity_kg": total_qty,
        "recycled_count": recycled_count,
        "processed_count": processed_count,
        "category_distribution": cat_dist,
        "fabric_distribution": fab_dist,
        "recovery_stats": recovery_stats
    }
@app.get("/api/analytics/sustainability", response_model=schemas.SustainabilityAnalytics)
def get_sustainability_analytics(
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    # Environmental metrics aggregate
    co2 = db.query(func.sum(AnalysisResult.co2_savings)).scalar() or 0.0
    water = db.query(func.sum(AnalysisResult.water_savings)).scalar() or 0.0
    landfill = db.query(func.sum(AnalysisResult.landfill_reduction)).scalar() or 0.0
    
    total_qty = db.query(func.sum(WasteBatch.quantity)).scalar() or 1.0
    diverted_qty = db.query(func.sum(WasteBatch.quantity)).filter(WasteBatch.status.in_(["Analyzed", "Processed"])).scalar() or 0.0
    
    avg_circ = db.query(func.avg(AnalysisResult.overall_circularity_score)).scalar() or 0.0
    
    # Generate some milestones
    milestones = [
        {"title": "Carbon Neutral Step", "desc": "Saved 500+ kg of CO2 equivalent emissions.", "achieved": co2 >= 500},
        {"title": "Water Conservator", "desc": "Conserved 100,000+ liters of water.", "achieved": water >= 100000},
        {"title": "Landfill Savior", "desc": "Diverted over 1 ton of textile waste.", "achieved": landfill >= 1000},
    ]
    
    return {
        "co2_saved_kg": round(co2, 1),
        "water_saved_liters": round(water, 1),
        "landfill_diverted_kg": round(landfill, 1),
        "diversion_rate": round((diverted_qty / total_qty * 100), 1) if total_qty > 0 else 0.0,
        "circularity_avg": round(avg_circ, 1),
        "milestones": milestones
    }
@app.get("/api/analytics/manufacturer", response_model=schemas.ManufacturerAnalytics)
def get_manufacturer_analytics(
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    # Requires Manufacturer or Admin
    if current_user.role not in ["Textile Manufacturer", "Administrator"]:
        raise HTTPException(status_code=403, detail="Access denied")
        
    query = db.query(WasteBatch).filter(WasteBatch.user_id == current_user.id)
    
    total_waste = query.with_entities(func.sum(WasteBatch.quantity)).scalar() or 0.0
    
    # Average circularity of analyzed manufacturer batches
    avg_circ = db.query(func.avg(AnalysisResult.overall_circularity_score))\
                 .join(WasteBatch)\
                 .filter(WasteBatch.user_id == current_user.id).scalar() or 0.0
                 
    # Recycled count
    analyzed_count = query.filter(WasteBatch.status.in_(["Analyzed", "Processed"])).count()
    total_count = query.count()
    recycled_pct = (analyzed_count / total_count * 100) if total_count > 0 else 0.0
    
    # Environmental savings
    co2 = db.query(func.sum(AnalysisResult.co2_savings)).join(WasteBatch).filter(WasteBatch.user_id == current_user.id).scalar() or 0.0
            
    # Waste breakdown by fabric type
    fabrics = query.with_entities(WasteBatch.fabric_type, func.count(WasteBatch.id)).group_by(WasteBatch.fabric_type).all()
    by_source = {fab: count for fab, count in fabrics}
    
    return {
        "waste_generated_kg": total_waste,
        "average_circularity": round(avg_circ, 1),
        "recycled_percentage": round(recycled_pct, 1),
        "co2_savings_kg": round(co2, 1),
        "waste_by_source": by_source
    }
@app.get("/api/analytics/admin", response_model=schemas.AdminAnalytics)
def get_admin_analytics(
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    if current_user.role != "Administrator":
        raise HTTPException(status_code=403, detail="Access restricted to Administrators")
        
    total_users = db.query(User).count()
    total_batches = db.query(WasteBatch).count()
    
    return {
        "total_users": total_users,
        "total_batches": total_batches,
        "active_connections": total_users,
        "system_status": "Healthy / Operational",
        "database_size_bytes": 0
    }

@app.get("/api/analytics/executive", response_model=schemas.ExecutiveAnalytics)
def get_executive_analytics(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role not in ["Administrator", "Sustainability Manager", "Recycling Facility Operator"]:
        raise HTTPException(status_code=403, detail="Access denied")

    total_batches = db.query(WasteBatch).count()
    total_waste = db.query(func.sum(WasteBatch.quantity)).scalar() or 0.0
    analyzed_batches = db.query(WasteBatch).filter(WasteBatch.status.in_(["Analyzed", "Processed"])).count()
    diverted_weight = db.query(func.sum(WasteBatch.quantity)).filter(WasteBatch.status.in_(["Analyzed", "Processed"])).scalar() or 0.0
    co2 = db.query(func.sum(AnalysisResult.co2_savings)).scalar() or 0.0
    water = db.query(func.sum(AnalysisResult.water_savings)).scalar() or 0.0
    circularity = db.query(func.avg(AnalysisResult.overall_circularity_score)).scalar() or 0.0
    material_rows = db.query(WasteBatch.fabric_type, func.count(WasteBatch.id)).group_by(WasteBatch.fabric_type).all()
    category_rows = db.query(WasteBatch.waste_category, func.count(WasteBatch.id)).filter(WasteBatch.waste_category.isnot(None)).group_by(WasteBatch.waste_category).all()
    category_quantity_rows = db.query(WasteBatch.waste_category, func.sum(WasteBatch.quantity)).filter(WasteBatch.waste_category.isnot(None)).group_by(WasteBatch.waste_category).all()
    return {
        "total_waste_kg": float(total_waste),
        "total_batches": total_batches,
        "analyzed_batches": analyzed_batches,
        "diversion_rate": round(diverted_weight / total_waste * 100, 1) if total_waste else 0.0,
        "co2_saved_kg": round(float(co2), 1),
        "water_saved_liters": round(float(water), 1),
        "circularity_average": round(float(circularity), 1),
        "material_distribution": {material: count for material, count in material_rows},
        "category_distribution": {category: count for category, count in category_rows},
        "category_quantities": {category: float(quantity) for category, quantity in category_quantity_rows},
    }
# --- USER MANAGEMENT ENDPOINTS (ADMIN ONLY) ---
@app.get("/api/users", response_model=List[schemas.UserResponse])
def list_users(
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    if current_user.role != "Administrator":
        raise HTTPException(status_code=403, detail="Access denied")
    return db.query(User).order_by(User.id.desc()).all()
@app.put("/api/users/{id}/role", response_model=schemas.UserResponse)
def update_user_role(
    id: int, 
    role_update: schemas.UserRoleUpdate, 
    current_user: User = Depends(get_current_user), 
    db: Session = Depends(get_db)
):
    if current_user.role != "Administrator":
        raise HTTPException(status_code=403, detail="Access denied")
        
    user = db.query(User).filter(User.id == id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
        
    user.role = role_update.role
    db.commit()
    db.refresh(user)
    return user
@app.delete("/api/users/{id}")
def delete_user(id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if current_user.role != "Administrator":
        raise HTTPException(status_code=403, detail="Access denied")
        
    user = db.query(User).filter(User.id == id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
        
    # Prevent deleting oneself
    if user.id == current_user.id:
        raise HTTPException(status_code=400, detail="Cannot delete your own admin account")
        
    db.delete(user)
    db.commit()
    return {"message": f"User {user.username} deleted successfully"}


# --- REPORTS ENDPOINTS (MODULE 13) ---
@app.get("/api/reports/pdf")
def export_pdf_report(
    status_filter: Optional[str] = None,
    fabric_type: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Export waste batches as PDF report.
    
    Query Parameters:
    - status_filter: Filter by batch status (Registered, Analyzed, Processed)
    - fabric_type: Filter by fabric type
    """
    query = db.query(WasteBatch)
    
    # Apply role-based filtering
    if current_user.role == "Textile Manufacturer":
        query = query.filter(WasteBatch.user_id == current_user.id)
    
    # Apply filters
    if status_filter:
        query = query.filter(WasteBatch.status == status_filter)
    if fabric_type:
        query = query.filter(WasteBatch.fabric_type == fabric_type)
    
    batches = query.order_by(WasteBatch.id.desc()).all()
    
    if not batches:
        raise HTTPException(status_code=404, detail="No batches found matching criteria")
    
    # Generate PDF
    pdf_content = reports.ReportGenerator.generate_pdf_report(
        batches=batches,
        report_title="Textile Waste Intelligence Report",
        user_name=current_user.username
    )
    
    return StreamingResponse(
        iter([pdf_content]),
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=textile_waste_report.pdf"}
    )


@app.get("/api/reports/excel")
def export_excel_report(
    status_filter: Optional[str] = None,
    fabric_type: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Export waste batches as Excel (XLSX) report.
    
    Query Parameters:
    - status_filter: Filter by batch status (Registered, Analyzed, Processed)
    - fabric_type: Filter by fabric type
    """
    query = db.query(WasteBatch)
    
    # Apply role-based filtering
    if current_user.role == "Textile Manufacturer":
        query = query.filter(WasteBatch.user_id == current_user.id)
    
    # Apply filters
    if status_filter:
        query = query.filter(WasteBatch.status == status_filter)
    if fabric_type:
        query = query.filter(WasteBatch.fabric_type == fabric_type)
    
    batches = query.order_by(WasteBatch.id.desc()).all()
    
    if not batches:
        raise HTTPException(status_code=404, detail="No batches found matching criteria")
    
    # Generate Excel
    excel_content = reports.ReportGenerator.generate_excel_report(
        batches=batches,
        report_title="Textile Waste Intelligence Report"
    )
    
    return StreamingResponse(
        iter([excel_content]),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": "attachment; filename=textile_waste_report.xlsx"}
    )


@app.get("/api/reports/csv")
def export_csv_report(
    status_filter: Optional[str] = None,
    fabric_type: Optional[str] = None,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Export waste batches as CSV report.
    
    Query Parameters:
    - status_filter: Filter by batch status (Registered, Analyzed, Processed)
    - fabric_type: Filter by fabric type
    """
    query = db.query(WasteBatch)
    
    # Apply role-based filtering
    if current_user.role == "Textile Manufacturer":
        query = query.filter(WasteBatch.user_id == current_user.id)
    
    # Apply filters
    if status_filter:
        query = query.filter(WasteBatch.status == status_filter)
    if fabric_type:
        query = query.filter(WasteBatch.fabric_type == fabric_type)
    
    batches = query.order_by(WasteBatch.id.desc()).all()
    
    if not batches:
        raise HTTPException(status_code=404, detail="No batches found matching criteria")
    
    # Generate CSV
    csv_content = reports.ReportGenerator.generate_csv_report(batches=batches)
    
    return StreamingResponse(
        iter([csv_content]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=textile_waste_report.csv"}
    )


# Health check endpoint
@app.get("/health")
@app.get("/api/health")
def health_check():
    """Health check endpoint for Render service monitoring."""
    try:
        fabric_health = get_fabric_classifier(load_model=False).health()
    except Exception as exc:
        print(
            f"[HEALTH] Fabric status check failed "
            f"exception={type(exc).__name__}",
            flush=True,
        )
        traceback.print_tb(exc.__traceback__)
        fabric_health = {
            "model_loaded": False,
            "model_available": False,
            "checkpoint_available": False,
            "model_status": "unavailable",
            "model_name": "EfficientNet-B0",
            "device": "unloaded",
            "num_classes": 9,
            "checkpoint_source": "unavailable",
            "load_stage": "unavailable",
        }

    postgres_ok = False
    mongodb_ok = False

    try:
        with database.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            postgres_ok = True
    except Exception as exc:
        original_exception = getattr(exc, "orig", None) or exc.__cause__ or exc
        sqlstate = (
            getattr(original_exception, "sqlstate", None)
            or getattr(original_exception, "pgcode", None)
            or "unavailable"
        )
        print(
            "[HEALTH] PostgreSQL check failed "
            f"driver={database.database_target['driver']} "
            f"sslmode={database.database_target['sslmode']} "
            f"cause_type={type(original_exception).__name__} "
            f"sqlstate={sqlstate} "
            f"detail={database.redact_database_error(str(original_exception), database.DATABASE_URL)}",
            flush=True,
        )
        postgres_ok = False

    try:
        mongo_db = mongo.get_mongo_db()
        if mongo_db is not None:
            mongo_db.command("ping")
            mongodb_ok = True
    except Exception:
        mongodb_ok = False

    health_response = {
        "status": "ok" if postgres_ok else "error",
        "model_loaded": fabric_health.get("model_loaded", False),
        "model_available": fabric_health.get("model_available", False),
        "checkpoint_available": fabric_health.get("checkpoint_available", False),
        "checkpoint_source_configured": fabric_health.get("checkpoint_source_configured", False),
        "remote_checkpoint_configured": fabric_health.get("remote_checkpoint_configured", False),
        "checkpoint_source": fabric_health.get("checkpoint_source", "unknown"),
        "model_load_stage": fabric_health.get("load_stage", "unknown"),
        "model_status": fabric_health.get("model_status", "unknown"),
        "model_name": fabric_health.get("model_name", "EfficientNet-B0"),
        "device": fabric_health.get("device", "unloaded"),
        "num_classes": fabric_health.get("num_classes", 9),
        "service": "Textile Waste Intelligence Platform API",
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "postgresql_connected": postgres_ok,
        "mongodb_connected": mongodb_ok
    }
    return JSONResponse(
        status_code=200 if postgres_ok else 503,
        content=health_response,
    )


