"""Local-only experimental FastAPI service for pinned AssetIQ CUDA reference."""
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path as FsPath
from typing import Annotated, Literal
import hashlib
import json
import math
import re
import numpy as np
from fastapi import FastAPI, HTTPException, Path as ApiPath, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from .streaming import FEATURES, DIGITAL, Reading, StreamEngine, StreamConflict, StreamCapacity
from .fixed_batch import FixedBatchScorer, EXECUTION_BATCH

ID_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"
Identifier = Annotated[str, Field(pattern=ID_PATTERN, min_length=1, max_length=64)]
StreamID = Annotated[str, ApiPath(pattern=ID_PATTERN, min_length=1, max_length=64)]
FLOAT32_MAX = float(np.finfo(np.float32).max)


class SensorValues(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tp2: float
    tp3: float
    h1: float
    dv_pressure: float
    reservoirs: float
    oil_temperature: float
    motor_current: float
    comp: float
    dv_eletric: float
    towers: float
    mpg: float
    lps: float
    pressure_switch: float
    oil_level: float
    caudal_impulses: float

    @field_validator("*", mode="before")
    @classmethod
    def validate_raw_sensor(cls, value, info):
        if type(value) not in (float, int):
            raise ValueError("Sensor values must be JSON numbers, not strings or booleans")
        if abs(value) > FLOAT32_MAX or not math.isfinite(value):
            raise ValueError("Sensor value must be finite float32")
        if info.field_name in DIGITAL and value not in (0, 1):
            raise ValueError("Digital sensor must be 0 or 1")
        return value


class Observation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timestamp: str
    segment_id: Identifier
    sensors: SensorValues

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value):
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}", value):
            raise ValueError("Expected local-naive YYYY-MM-DDTHH:MM:SS timestamp")
        datetime.fromisoformat(value)
        return value


class ReadingsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    asset_id: Identifier
    partition: Literal["train", "validation", "demo"]
    readings: list[Observation] = Field(min_length=1, max_length=512)


def file_sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_registry_engine(root=None):
    """Load the verified numeric registry version once at startup."""
    import mlflow
    from mlflow import MlflowClient
    root = FsPath(root) if root is not None else FsPath(__file__).resolve().parents[2]
    reports = root / "reports/metrics"
    report = json.loads((reports / "PK01_cuda_model_packaging_report.json").read_text(encoding="utf-8-sig"))
    manifest = json.loads((reports / "PK01_cuda_bundle_manifest.json").read_text(encoding="utf-8-sig"))
    if report["bundle_manifest"] != manifest:
        raise RuntimeError("Packaging report / manifest mismatch")
    if not (report["single_window_demo_qualified"] and report["parity"]["registry_reload_parity_passed"]
            and report["parity"]["threshold_decision_differences"] == 0
            and report["inference_device"] == "cuda" and report["cpu_fallback"] is False
            and report["production_approved"] is False):
        raise RuntimeError("Model is not qualified for this experimental CUDA demo")
    bundle = root / "artifacts/model_packaging/C01_cuda/bundle"
    for filename, expected in manifest["bundle_files"].items():
        if file_sha256(bundle / filename) != expected:
            raise RuntimeError("Local bundle integrity check failed")
    for rel, expected in manifest["inference_source_sha256"].items():
        if file_sha256(root / rel) != expected:
            raise RuntimeError("Inference source integrity check failed")
    contract = json.loads((bundle / "contract.json").read_text(encoding="utf-8"))
    policy = contract["frozen_policy"]
    threshold = float(policy["activation_threshold"])
    if (tuple(contract["input_contract"]["feature_names"]) != FEATURES
        or tuple(contract["input_contract"]["shape"][1:]) != (60, 15)
        or contract["input_contract"]["intra_segment_interval_seconds"] != [8, 15]
        or contract["candidate"] != "C01" or contract["production_approved"] is not False
        or contract["runtime_requirements"]["inference_device"] != "cuda"
        or contract["runtime_requirements"]["cpu_fallback"] is not False
        or contract["provenance"]["frozen_protocol_sha256"] != manifest["frozen_protocol_sha256"]
        or contract["checkpoint_sha256"] != manifest["checkpoint_sha256"]
        or threshold != manifest["policy_threshold"]
        or policy["policy"] != "P03" or contract["readiness_mode"] != "R01"
        or policy["recovery_threshold"] != threshold or policy["recovery_ratio"] != 1.0
        or policy["confirmation_readings"] != 3 or policy["recovery_readings"] != 1
        or policy["cooldown_seconds"] != 0 or policy["strict_activation_comparison"] != ">"
        or policy["recovery_comparison"] != "<="):
        raise RuntimeError("Frozen inference / policy contract mismatch")
    info = report["mlflow"]
    name, version = info["registered_model_name"], str(info["registered_model_version"])
    if name != "AssetIQ_C01_CUDA_Experimental" or not version.isdigit():
        raise RuntimeError("Numeric experimental registry version required")
    uri = f"models:/{name}/{version}"
    if uri != info["registry_uri"]:
        raise RuntimeError("Registry URI mismatch")
    db = root / "mlflow.db"
    if not db.is_file():
        raise RuntimeError("Local MLflow SQLite database is missing")
    tracking_uri = f"sqlite:///{db.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_registry_uri(tracking_uri)
    registered = MlflowClient().get_model_version(name, version)
    if (registered.tags.get("production_approved") != "false"
        or registered.tags.get("validation_status") != "cuda_development_score_and_threshold_parity_passed"
        or registered.tags.get("frozen_protocol_sha256") != manifest["frozen_protocol_sha256"]
        or registered.tags.get("checkpoint_sha256") != manifest["checkpoint_sha256"]):
        raise RuntimeError("Registry tags do not match package provenance")
    model = mlflow.pyfunc.load_model(uri)
    # The model-from-code scorer verifies packaged weights on load.
    packaged = model.unwrap_python_model().scorer
    if packaged.contract != contract:
        raise RuntimeError("Registry model contract differs from verified local contract")
    metadata = {"project": "AssetIQ", "candidate": "C01", "registry_uri": uri,
                "inference_device": "cuda", "sequence_length": 60,
                "feature_names": list(FEATURES), "activation_threshold": threshold,
                "confirmation_readings": 3, "recovery_readings": 1, "cooldown_seconds": 0,
                "deployment_status": "experimental_offline_only", "production_approved": False,
                "real_notifications_sent": False, "state_storage": "process_local_memory",
                "model_execution_batch_size": EXECUTION_BATCH,
                "padding_strategy": "repeat_last_valid_window_discard_padding_scores"}
    return StreamEngine(FixedBatchScorer(model.predict), threshold, metadata)


def create_app(engine_factory=None):
    factory = engine_factory or load_registry_engine

    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = factory()
        try:
            yield
        finally:
            app.state.engine = None

    app = FastAPI(title="AssetIQ Experimental Inference", version="0.1.0", lifespan=lifespan,
                  description="Development/demo replay only. Scores are not failure probabilities. "
                              "No operational approval or real notifications.")

    @app.get("/health")
    def health(request: Request):
        return {"status": "ready", "production_approved": False,
                "candidate": request.app.state.engine.metadata["candidate"]}

    @app.get("/v1/model")
    def model_info(request: Request):
        return request.app.state.engine.metadata

    @app.get("/v1/streams/{stream_id}")
    def stream_status(stream_id: StreamID, request: Request):
        status = request.app.state.engine.status(stream_id)
        if status is None:
            raise HTTPException(status_code=404, detail="Unknown stream")
        return status

    @app.delete("/v1/streams/{stream_id}")
    def reset_stream(stream_id: StreamID, request: Request):
        return {"stream_id": stream_id, "deleted": request.app.state.engine.reset(stream_id),
                "real_notifications_sent": False}

    @app.post("/v1/streams/{stream_id}/readings")
    def ingest(stream_id: StreamID, payload: ReadingsRequest, request: Request):
        readings = [Reading(datetime.fromisoformat(r.timestamp), r.segment_id,
                            tuple(getattr(r.sensors, f) for f in FEATURES))
                    for r in payload.readings]
        try:
            rows = request.app.state.engine.process(stream_id, payload.asset_id, payload.partition, readings)
        except StreamCapacity as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except StreamConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid inference input") from None
        except Exception:
            # Do not expose the local registry path, device exception or traceback.
            raise HTTPException(status_code=503, detail="Inference unavailable; stream state unchanged") from None
        return {"stream_id": stream_id, "asset_id": payload.asset_id, "partition": payload.partition,
                "candidate": "C01", "deployment_status": "experimental_offline_only",
                "production_approved": False, "real_notifications_sent": False, "results": rows}

    return app


app = create_app()
