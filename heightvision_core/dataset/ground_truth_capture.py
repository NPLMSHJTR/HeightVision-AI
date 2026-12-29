"""Phase 05 Real-World Ground Truth Capture Kit, Schema QC, Anonymization & Privacy Lifecycle Manager.

Backward-compatible with Phase 04 while implementing full Phase 05 P0 requirements:
- Strict 5-concept height separation (`physical_stadiometer_truth` ONLY for gold Mode A).
- Anonymous subject ID generator (`SubjectAnonymizer`) blocking names, phone numbers, emails, IDs & paths.
- Physical stadiometer session tracking (`PhysicalHeightSession`): instrument model, calibration status,
  calibration date, repeated readings, repeatability spread check, operator & timestamp.
- Hard anti-fabrication guard: NEVER allows model predictions (`model_prediction_forbidden`) or
  uncalibrated instruments (`instrument_calibrated=False`) to act as physical Ground Truth.
- Full image integrity verification (`verify_image_integrity`) with SHA-256 digest & duplicate hash detection.
- Privacy & consent governance (`GroundTruthDatasetManager`): default local-only storage, explicit cloud
  upload authorization gate, consent update/revocation/subject deletion, log sanitization, and
  tamper-evident dataset SHA-256 manifest verification.
- Printable DICT_4X4_50 ArUco & checkerboard calibration sheets + on-site capture readiness inspector.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


HEIGHT_TRUTH_CATEGORIES = frozenset({
    "physical_stadiometer_truth",
    "smpl_model_inferred",
    "multiview_3d_keypoint_height",
    "image_pixel_height",
    "camera_geometry_recovered",
})

GOLD_HEIGHT_PROTOCOLS = frozenset({
    "stadiometer_barefoot_frankfurt_plane",
    "wall_steel_tape_calibrated_double_read",
    "clinical_anthropometer",
    "3d_optical_body_scanner_verified",
})

VALID_CONSENT_FOR_PROCESSING = frozenset({
    "informed_written_consent",
    "guardian_written_consent_minor",
    "public_license_verified",
})

VALID_HEIGHT_SOURCE_TYPES = frozenset({
    "physical_instrument",
    "unlabeled",
    "model_prediction_forbidden",
})

NON_GOLD_FOOT_CONTACT_STATES = frozenset({
    "standing_on_step_or_platform",
    "feet_suspended_off_floor",
    "feet_occluded",
    "feet_cropped",
})

_PII_PATH_RE = re.compile(
    r"(^[A-Za-z]:[\\/]+|/home/|/Users/|MyDrive)",
    re.IGNORECASE,
)
_PII_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PII_PHONE_RE = re.compile(r"(?<!\d)(?:\+?86[- ]?)?1[3-9]\d{9}(?!\d)|(?<!\d)\d{3}[-.\s]\d{3,4}[-.\s]\d{4}(?!\d)")
_PII_CN_ID_RE = re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)")
_PII_CHINESE_NAME_RE = re.compile(r"[\u4e00-\u9fff]{2,4}")
_ANON_ID_ALLOWED_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-.]{1,63}$")


def sanitize_log_message(message: str) -> str:
    """Redact emails, phone numbers, ID cards, and local paths from log strings."""
    cleaned = _PII_EMAIL_RE.sub("[REDACTED_EMAIL]", message)
    cleaned = _PII_PHONE_RE.sub("[REDACTED_PHONE]", cleaned)
    cleaned = _PII_CN_ID_RE.sub("[REDACTED_ID]", cleaned)
    cleaned = re.sub(r"[A-Za-z]:\\[^\s\"']+", "[REDACTED_PATH]", cleaned)
    cleaned = re.sub(r"/(?:home|Users)/[^\s\"']+", "[REDACTED_PATH]", cleaned)
    return cleaned


class SubjectAnonymizer:
    """Generates & audits strictly anonymized subject/operator IDs without storing raw PII."""

    @staticmethod
    def generate_anonymous_subject_id(prefix: str = "hv_subj") -> str:
        """Create an opaque random anonymous subject identifier (e.g., hv_subj_9f4a21c8e30b)."""
        clean_prefix = re.sub(r"[^A-Za-z0-9_]", "", prefix) or "hv_subj"
        return f"{clean_prefix}_{secrets.token_hex(6)}"

    @staticmethod
    def pseudonymize_external_key(raw_key: str, salt: str, prefix: str = "hv_subj") -> str:
        """Deterministic one-way SHA-256 pseudonym for local de-identification (never stores raw_key)."""
        if not salt or len(salt) < 8:
            raise ValueError("Pseudonymization requires a private local salt of at least 8 characters.")
        digest = hashlib.sha256(f"{salt}::{raw_key}".encode("utf-8")).hexdigest()[:12]
        return f"{prefix}_{digest}"

    @staticmethod
    def validate_anonymous_id(identifier: str) -> Tuple[bool, List[str]]:
        """Audit whether an ID is free of obvious PII (phone, email, national ID, path, personal name)."""
        reasons: List[str] = []
        if not identifier or not isinstance(identifier, str):
            return False, ["empty_identifier"]
        if _PII_PATH_RE.search(identifier):
            reasons.append("contains_local_path")
        if _PII_EMAIL_RE.search(identifier):
            reasons.append("contains_email")
        if _PII_PHONE_RE.search(identifier):
            reasons.append("contains_phone_number")
        if _PII_CN_ID_RE.search(identifier):
            reasons.append("contains_national_id_pattern")
        if _PII_CHINESE_NAME_RE.search(identifier):
            reasons.append("contains_non_ascii_personal_name_characters")
        if " " in identifier.strip():
            reasons.append("contains_whitespace_possible_full_name")
        if not _ANON_ID_ALLOWED_RE.match(identifier):
            reasons.append("invalid_anonymous_id_characters")
        return len(reasons) == 0, reasons


@dataclass
class PhysicalHeightSession:
    """Single calibrated physical height measurement session (supports repeated readings)."""

    session_id: str
    person_id: str
    instrument_model: str
    instrument_calibrated: bool
    repeated_readings_cm: List[float]
    protocol: str = "stadiometer_barefoot_frankfurt_plane"
    instrument_last_calibrated_date: Optional[str] = None
    operator_id: Optional[str] = None
    measured_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    shod_height_cm: Optional[float] = None
    measured_sole_thickness_cm: Optional[float] = None
    instrument_resolution_cm: float = 0.1
    notes: Optional[str] = None

    @property
    def repeat_count(self) -> int:
        return len(self.repeated_readings_cm)

    @property
    def mean_height_cm(self) -> Optional[float]:
        if not self.repeated_readings_cm:
            return None
        return round(float(np.mean(self.repeated_readings_cm)), 2)

    @property
    def repeat_spread_cm(self) -> float:
        if len(self.repeated_readings_cm) < 2:
            return 0.0
        return round(float(max(self.repeated_readings_cm) - min(self.repeated_readings_cm)), 3)

    @property
    def measurement_uncertainty_cm(self) -> float:
        if len(self.repeated_readings_cm) < 2:
            return round(max(0.2, float(self.instrument_resolution_cm)), 3)
        sd = float(np.std(self.repeated_readings_cm, ddof=1))
        return round(float(np.hypot(self.instrument_resolution_cm, sd)), 3)

    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "repeat_count": self.repeat_count,
            "mean_height_cm": self.mean_height_cm,
            "repeat_spread_cm": self.repeat_spread_cm,
            "measurement_uncertainty_cm": self.measurement_uncertainty_cm,
        }


@dataclass
class GroundTruthRecord:
    """Phase 04/05 schema record aligned 1-to-1 with `data/ground_truth_schema.json`."""

    sample_id: str
    person_id: str
    true_height_cm: Optional[float]
    height_measurement_protocol: str
    image_id: str
    camera_id: Optional[str] = None
    camera_intrinsics: Optional[Dict[str, Any]] = None
    camera_extrinsics: Optional[Dict[str, Any]] = None
    reference_type: str = "none"
    reference_dimensions: Optional[Dict[str, Any]] = None
    ground_plane_valid: Optional[bool] = None
    image_resolution: Tuple[int, int] = (1280, 960)
    capture_distance: Optional[float] = None
    pose_category: str = "unknown"
    occlusion_category: str = "unknown"
    footwear_category: str = "unknown"
    annotation_status: str = "unannotated"
    consent_status: str = "pending_consent_do_not_use"
    height_truth_category: str = "physical_stadiometer_truth"
    shod_height_cm: Optional[float] = None
    measured_sole_thickness_cm: Optional[float] = None
    split: str = "unassigned"
    domain: str = "real_photo_mode_a"
    privacy_local_only: bool = True
    notes: Optional[str] = None
    # Phase 05 physical capture, instrument QC, camera provenance & governance fields
    height_source_type: str = "physical_instrument"
    repeated_height_readings_cm: Optional[List[float]] = None
    measurement_repeat_count: Optional[int] = None
    measurement_uncertainty_cm: Optional[float] = None
    instrument_model: Optional[str] = None
    instrument_calibrated: Optional[bool] = None
    instrument_last_calibrated_date: Optional[str] = None
    measured_at_utc: Optional[str] = None
    operator_id: Optional[str] = None
    image_sha256: Optional[str] = None
    annotation_file_id: Optional[str] = None
    camera_model: Optional[str] = None
    lens_focal_length_mm: Optional[float] = None
    view_angle_label: Optional[str] = None
    capture_environment: Optional[str] = None
    ground_flatness_deg: Optional[float] = None
    foot_ground_contact_state: str = "unknown"
    consent_timestamp_utc: Optional[str] = None
    cloud_upload_authorized: bool = False

    def attach_physical_session(self, session: PhysicalHeightSession) -> "GroundTruthRecord":
        """Populate physical stadiometer measurements strictly from a verified PhysicalHeightSession."""
        self.person_id = session.person_id
        self.true_height_cm = session.mean_height_cm
        self.height_source_type = "physical_instrument"
        self.height_measurement_protocol = session.protocol
        self.repeated_height_readings_cm = [round(float(x), 2) for x in session.repeated_readings_cm]
        self.measurement_repeat_count = session.repeat_count
        self.measurement_uncertainty_cm = session.measurement_uncertainty_cm
        self.instrument_model = session.instrument_model
        self.instrument_calibrated = bool(session.instrument_calibrated)
        self.instrument_last_calibrated_date = session.instrument_last_calibrated_date
        self.measured_at_utc = session.measured_at_utc
        self.operator_id = session.operator_id
        if session.shod_height_cm is not None:
            self.shod_height_cm = session.shod_height_cm
        if session.measured_sole_thickness_cm is not None:
            self.measured_sole_thickness_cm = session.measured_sole_thickness_cm
        return self

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["image_resolution"] = [int(self.image_resolution[0]), int(self.image_resolution[1])]
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "GroundTruthRecord":
        res = raw.get("image_resolution", [1280, 960])
        reps = raw.get("repeated_height_readings_cm")
        return cls(
            sample_id=str(raw["sample_id"]),
            person_id=str(raw["person_id"]),
            true_height_cm=float(raw["true_height_cm"]) if raw.get("true_height_cm") is not None else None,
            height_measurement_protocol=str(raw.get("height_measurement_protocol", "unknown")),
            image_id=str(raw["image_id"]),
            camera_id=raw.get("camera_id"),
            camera_intrinsics=raw.get("camera_intrinsics"),
            camera_extrinsics=raw.get("camera_extrinsics"),
            reference_type=str(raw.get("reference_type", "none")),
            reference_dimensions=raw.get("reference_dimensions"),
            ground_plane_valid=raw.get("ground_plane_valid"),
            image_resolution=(int(res[0]), int(res[1])),
            capture_distance=float(raw["capture_distance"]) if raw.get("capture_distance") is not None else None,
            pose_category=str(raw.get("pose_category", "unknown")),
            occlusion_category=str(raw.get("occlusion_category", "unknown")),
            footwear_category=str(raw.get("footwear_category", "unknown")),
            annotation_status=str(raw.get("annotation_status", "unannotated")),
            consent_status=str(raw.get("consent_status", "pending_consent_do_not_use")),
            height_truth_category=str(raw.get("height_truth_category", "physical_stadiometer_truth")),
            shod_height_cm=float(raw["shod_height_cm"]) if raw.get("shod_height_cm") is not None else None,
            measured_sole_thickness_cm=(
                float(raw["measured_sole_thickness_cm"]) if raw.get("measured_sole_thickness_cm") is not None else None
            ),
            split=str(raw.get("split", "unassigned")),
            domain=str(raw.get("domain", "real_photo_mode_a")),
            privacy_local_only=bool(raw.get("privacy_local_only", True)),
            notes=raw.get("notes"),
            height_source_type=str(raw.get("height_source_type", "physical_instrument")),
            repeated_height_readings_cm=[float(x) for x in reps] if reps is not None else None,
            measurement_repeat_count=(
                int(raw["measurement_repeat_count"]) if raw.get("measurement_repeat_count") is not None else None
            ),
            measurement_uncertainty_cm=(
                float(raw["measurement_uncertainty_cm"]) if raw.get("measurement_uncertainty_cm") is not None else None
            ),
            instrument_model=raw.get("instrument_model"),
            instrument_calibrated=raw.get("instrument_calibrated"),
            instrument_last_calibrated_date=raw.get("instrument_last_calibrated_date"),
            measured_at_utc=raw.get("measured_at_utc"),
            operator_id=raw.get("operator_id"),
            image_sha256=raw.get("image_sha256"),
            annotation_file_id=raw.get("annotation_file_id"),
            camera_model=raw.get("camera_model"),
            lens_focal_length_mm=(
                float(raw["lens_focal_length_mm"]) if raw.get("lens_focal_length_mm") is not None else None
            ),
            view_angle_label=raw.get("view_angle_label"),
            capture_environment=raw.get("capture_environment"),
            ground_flatness_deg=(
                float(raw["ground_flatness_deg"]) if raw.get("ground_flatness_deg") is not None else None
            ),
            foot_ground_contact_state=str(raw.get("foot_ground_contact_state", "unknown")),
            consent_timestamp_utc=raw.get("consent_timestamp_utc"),
            cloud_upload_authorized=bool(raw.get("cloud_upload_authorized", False)),
        )


def verify_image_integrity(
    image_path: str | Path,
    min_width: int = 320,
    min_height: int = 320,
) -> Dict[str, Any]:
    """Verify local photograph readability, resolution, and compute SHA-256 without exporting local path."""
    p = Path(image_path)
    issues: List[str] = []
    if not p.exists() or not p.is_file():
        return {"valid": False, "image_sha256": None, "resolution": None, "size_bytes": 0, "issues": ["file_not_found"]}
    raw_bytes = p.read_bytes()
    if len(raw_bytes) == 0:
        return {"valid": False, "image_sha256": None, "resolution": None, "size_bytes": 0, "issues": ["empty_image_file"]}

    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return {
            "valid": False,
            "image_sha256": sha256_hex,
            "resolution": None,
            "size_bytes": len(raw_bytes),
            "issues": ["corrupt_or_unreadable_image"],
        }
    h, w = img.shape[:2]
    if w < min_width or h < min_height:
        issues.append(f"resolution_below_minimum({w}x{h}<{min_width}x{min_height})")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap_var < 15.0:
        issues.append(f"extreme_blur_or_blank_frame(laplacian_var={lap_var:.2f})")
    return {
        "valid": len(issues) == 0,
        "image_name": p.name,
        "image_sha256": sha256_hex,
        "resolution": [int(w), int(h)],
        "size_bytes": len(raw_bytes),
        "laplacian_var": round(lap_var, 2),
        "issues": issues,
    }


def validate_ground_truth_record(
    record: GroundTruthRecord,
    max_repeat_spread_cm: float = 0.8,
) -> Dict[str, Any]:
    """Audit a single record for schema compliance, physical QC, Mode A eligibility, consent & privacy."""
    errors: List[str] = []
    warnings: List[str] = []
    anomaly_flags: List[str] = []

    if not record.sample_id or not record.person_id or not record.image_id:
        errors.append("missing_required_identifier(sample_id/person_id/image_id)")

    # Privacy check: forbid absolute paths / emails / phone numbers / national IDs inside metadata
    for field_name in ("sample_id", "person_id", "image_id", "camera_id", "operator_id", "notes"):
        val = getattr(record, field_name)
        if isinstance(val, str):
            if _PII_PATH_RE.search(val):
                errors.append(f"privacy_violation_local_path_in_{field_name}")
            if _PII_EMAIL_RE.search(val):
                errors.append(f"privacy_violation_email_in_{field_name}")
            if _PII_PHONE_RE.search(val):
                errors.append(f"privacy_violation_phone_in_{field_name}")
            if _PII_CN_ID_RE.search(val):
                errors.append(f"privacy_violation_national_id_in_{field_name}")

    anon_ok, anon_reasons = SubjectAnonymizer.validate_anonymous_id(record.person_id)
    if not anon_ok:
        for r_code in anon_reasons:
            if r_code != "contains_local_path":  # already logged above
                errors.append(f"privacy_violation_person_id_{r_code}")

    if record.operator_id is not None:
        op_ok, op_reasons = SubjectAnonymizer.validate_anonymous_id(record.operator_id)
        if not op_ok:
            errors.append(f"privacy_violation_operator_id({','.join(op_reasons)})")

    # Consent enforcement
    if record.consent_status == "withdrawn_delete_immediately":
        errors.append("consent_withdrawn_must_delete_record_and_media")
    elif record.consent_status not in VALID_CONSENT_FOR_PROCESSING:
        errors.append(f"invalid_or_pending_consent({record.consent_status})")

    # Anti-fabrication guard: NEVER backfill true_height_cm from model predictions!
    if record.height_source_type == "model_prediction_forbidden":
        errors.append("forbidden_model_prediction_used_as_ground_truth")
    elif record.height_source_type not in VALID_HEIGHT_SOURCE_TYPES:
        errors.append(f"unknown_height_source_type({record.height_source_type})")

    # 5-concept height truth separation
    if record.height_truth_category not in HEIGHT_TRUTH_CATEGORIES:
        errors.append(f"unknown_height_truth_category({record.height_truth_category})")

    if record.true_height_cm is not None and not (40.0 <= record.true_height_cm <= 260.0):
        errors.append(f"true_height_cm_out_of_physical_range({record.true_height_cm})")
        anomaly_flags.append("height_out_of_range")

    # Repeated measurement spread & consistency QC
    repeat_spread_cm: Optional[float] = None
    if record.repeated_height_readings_cm is not None:
        reps = [float(x) for x in record.repeated_height_readings_cm]
        if len(reps) == 0:
            warnings.append("empty_repeated_height_readings_list")
        else:
            if any(not (40.0 <= v <= 260.0) for v in reps):
                errors.append("repeated_height_reading_out_of_physical_range")
            if record.measurement_repeat_count is not None and record.measurement_repeat_count != len(reps):
                errors.append(
                    f"measurement_repeat_count_mismatch({record.measurement_repeat_count}!={len(reps)})"
                )
            repeat_spread_cm = round(float(max(reps) - min(reps)), 3) if len(reps) >= 2 else 0.0
            if repeat_spread_cm > max_repeat_spread_cm:
                anomaly_flags.append(f"repeated_measurement_spread_excessive({repeat_spread_cm}cm>{max_repeat_spread_cm}cm)")
                warnings.append(f"重复测量偏差过大 ({repeat_spread_cm:.2f}cm > {max_repeat_spread_cm:.2f}cm)，需复核身高尺读数。")
            if record.true_height_cm is not None:
                mean_r = float(np.mean(reps))
                if abs(mean_r - record.true_height_cm) > 0.30:
                    anomaly_flags.append(f"true_height_diverges_from_repeat_mean({abs(mean_r - record.true_height_cm):.2f}cm)")
                    errors.append("true_height_cm_inconsistent_with_repeated_readings_mean")

    # Instrument calibration QC
    if record.instrument_calibrated is False:
        anomaly_flags.append("instrument_uncalibrated")

    # Ground flatness & foot contact QC
    if record.ground_flatness_deg is not None and abs(record.ground_flatness_deg) > 2.0:
        anomaly_flags.append(f"floor_slope_exceeds_2deg({record.ground_flatness_deg}deg)")
        warnings.append(f"实测地面坡度 {record.ground_flatness_deg:.2f}° > 2.0°，不适合作为标准平地 Mode A 金标准。")
    if record.foot_ground_contact_state in NON_GOLD_FOOT_CONTACT_STATES:
        anomaly_flags.append(f"non_gold_foot_contact({record.foot_ground_contact_state})")

    # Mode A gold eligibility audit
    eligible_for_mode_a_gold = True
    mode_a_blockers: List[str] = []
    if record.true_height_cm is None:
        eligible_for_mode_a_gold = False
        mode_a_blockers.append("missing_true_height_cm")
    if record.height_source_type != "physical_instrument":
        eligible_for_mode_a_gold = False
        mode_a_blockers.append(f"non_physical_height_source({record.height_source_type})")
    if record.instrument_calibrated is False:
        eligible_for_mode_a_gold = False
        mode_a_blockers.append("measurement_instrument_uncalibrated")
    elif record.instrument_calibrated is None:
        warnings.append("instrument_calibration_status_unspecified")
    if repeat_spread_cm is not None and repeat_spread_cm > max_repeat_spread_cm:
        eligible_for_mode_a_gold = False
        mode_a_blockers.append(f"repeated_measurement_spread_excessive({repeat_spread_cm}cm)")
    if record.height_truth_category != "physical_stadiometer_truth":
        eligible_for_mode_a_gold = False
        mode_a_blockers.append(f"non_stadiometer_category({record.height_truth_category})")
    if record.height_measurement_protocol not in GOLD_HEIGHT_PROTOCOLS:
        eligible_for_mode_a_gold = False
        mode_a_blockers.append(f"unverified_measurement_protocol({record.height_measurement_protocol})")
    if record.reference_type == "none" and not (
        record.camera_intrinsics and record.camera_intrinsics.get("intrinsics_verified")
    ):
        eligible_for_mode_a_gold = False
        mode_a_blockers.append("missing_reference_and_verified_intrinsics")
    if record.reference_type != "none" and not record.reference_dimensions:
        eligible_for_mode_a_gold = False
        mode_a_blockers.append("missing_reference_dimensions")
    if record.ground_plane_valid is False or (record.ground_flatness_deg is not None and abs(record.ground_flatness_deg) > 2.0):
        warnings.append("ground_plane_marked_invalid_use_for_stress_test_only")
    if record.foot_ground_contact_state in NON_GOLD_FOOT_CONTACT_STATES:
        eligible_for_mode_a_gold = False
        mode_a_blockers.append(f"foot_contact_not_floor_grounded({record.foot_ground_contact_state})")

    if record.camera_intrinsics:
        rms = record.camera_intrinsics.get("calibration_rms_px")
        if rms is not None and float(rms) > 1.0:
            warnings.append(f"camera_intrinsics_rms_high({rms}px)")
    else:
        warnings.append("camera_intrinsics_missing_explicit_null")

    if record.capture_distance is None:
        warnings.append("capture_distance_unmeasured_explicit_null")

    return {
        "sample_id": record.sample_id,
        "schema_valid": len(errors) == 0,
        "eligible_for_mode_a_gold": bool(len(errors) == 0 and eligible_for_mode_a_gold),
        "mode_a_blockers": mode_a_blockers,
        "repeat_spread_cm": repeat_spread_cm,
        "anomaly_flags": anomaly_flags,
        "is_anomalous": len(anomaly_flags) > 0,
        "errors": errors,
        "warnings": warnings,
    }


def validate_dataset_manifest(
    records: List[GroundTruthRecord],
    max_repeat_spread_cm: float = 0.8,
) -> Dict[str, Any]:
    """Validate an entire manifest for person_id split leakage, duplicates, anomalies & Mode A readiness."""
    seen_ids = set()
    seen_img_ids = set()
    seen_hashes: Dict[str, str] = {}
    duplicate_ids: List[str] = []
    duplicate_image_ids: List[str] = []
    duplicate_image_hashes: List[Dict[str, str]] = []
    person_splits: Dict[str, set] = {}
    per_record: List[Dict[str, Any]] = []
    gold_count = 0
    invalid_count = 0
    anomalous_samples: List[Dict[str, Any]] = []

    for r in records:
        if r.sample_id in seen_ids:
            duplicate_ids.append(r.sample_id)
        seen_ids.add(r.sample_id)
        if r.image_id in seen_img_ids:
            duplicate_image_ids.append(r.image_id)
        seen_img_ids.add(r.image_id)
        if r.image_sha256:
            if r.image_sha256 in seen_hashes:
                duplicate_image_hashes.append({
                    "sample_id": r.sample_id,
                    "duplicate_of": seen_hashes[r.image_sha256],
                    "image_sha256": r.image_sha256,
                })
            else:
                seen_hashes[r.image_sha256] = r.sample_id

        if r.split != "unassigned":
            person_splits.setdefault(r.person_id, set()).add(r.split)
        res = validate_ground_truth_record(r, max_repeat_spread_cm=max_repeat_spread_cm)
        per_record.append(res)
        if res["eligible_for_mode_a_gold"]:
            gold_count += 1
        if not res["schema_valid"]:
            invalid_count += 1
        if res["is_anomalous"]:
            anomalous_samples.append({
                "sample_id": r.sample_id,
                "person_id": r.person_id,
                "anomaly_flags": res["anomaly_flags"],
            })

    person_leakage = {pid: sorted(splits) for pid, splits in person_splits.items() if len(splits) > 1}
    return {
        "total_records": len(records),
        "unique_persons": len({r.person_id for r in records}),
        "unique_cameras": len({r.camera_id for r in records if r.camera_id}),
        "valid_schema_count": len(records) - invalid_count,
        "invalid_schema_count": invalid_count,
        "mode_a_gold_eligible_count": gold_count,
        "real_data_status": "READY" if gold_count > 0 else "WAITING_FOR_REAL_DATA",
        "duplicate_sample_ids": duplicate_ids,
        "duplicate_image_ids": duplicate_image_ids,
        "duplicate_image_hashes": duplicate_image_hashes,
        "anomalous_sample_count": len(anomalous_samples),
        "anomalous_samples": anomalous_samples,
        "person_split_leakage": person_leakage,
        "has_leakage": len(person_leakage) > 0,
        "per_record_audits": per_record,
    }


class GroundTruthDatasetManager:
    """Multi-photo / multi-session / multi-camera local Ground Truth repository with privacy & SHA-256 governance."""

    def __init__(self, dataset_version: str = "hv_gt_v0.5.0") -> None:
        self.dataset_version = dataset_version
        self._subjects: Dict[str, Dict[str, Any]] = {}
        self._sessions: Dict[str, PhysicalHeightSession] = {}
        self._records: Dict[str, GroundTruthRecord] = {}
        self._audit_log: List[Dict[str, Any]] = []

    def register_subject(
        self,
        consent_status: str = "informed_written_consent",
        cloud_upload_authorized: bool = False,
        person_id: Optional[str] = None,
    ) -> str:
        """Register an anonymized subject with explicit consent tracking."""
        pid = person_id or SubjectAnonymizer.generate_anonymous_subject_id()
        ok, reasons = SubjectAnonymizer.validate_anonymous_id(pid)
        if not ok:
            raise ValueError(f"Rejected non-anonymous subject ID: {reasons}")
        self._subjects[pid] = {
            "person_id": pid,
            "consent_status": consent_status,
            "cloud_upload_authorized": bool(cloud_upload_authorized),
            "registered_at_utc": datetime.now(timezone.utc).isoformat(),
            "consent_updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        self._audit_log.append({
            "event": "register_subject",
            "person_id": pid,
            "consent_status": consent_status,
            "cloud_upload_authorized": bool(cloud_upload_authorized),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        })
        return pid

    def record_physical_session(self, session: PhysicalHeightSession) -> Dict[str, Any]:
        """Store a physical height measurement session after verifying subject anonymity & repeatability."""
        ok, reasons = SubjectAnonymizer.validate_anonymous_id(session.person_id)
        if not ok:
            raise ValueError(f"Non-anonymous person_id in physical session: {reasons}")
        if not session.repeated_readings_cm:
            raise ValueError("PhysicalHeightSession requires at least 1 real physical measurement reading.")
        if any(not (40.0 <= v <= 260.0) for v in session.repeated_readings_cm):
            raise ValueError("Physical height reading out of valid range [40, 260] cm.")
        self._sessions[session.session_id] = session
        if session.person_id not in self._subjects:
            self.register_subject(person_id=session.person_id, consent_status="pending_consent_do_not_use")
        return session.to_dict()

    def add_record(
        self,
        record: GroundTruthRecord,
        session_id: Optional[str] = None,
        local_image_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        """Add a photo record, optionally linking a PhysicalHeightSession & verifying local image SHA-256."""
        if session_id is not None:
            if session_id not in self._sessions:
                raise KeyError(f"Unknown physical session_id '{session_id}'")
            record.attach_physical_session(self._sessions[session_id])

        if record.person_id in self._subjects:
            subj = self._subjects[record.person_id]
            if record.consent_status == "pending_consent_do_not_use":
                record.consent_status = subj["consent_status"]
            if not record.consent_timestamp_utc:
                record.consent_timestamp_utc = subj["consent_updated_at_utc"]
            record.cloud_upload_authorized = bool(record.cloud_upload_authorized and subj["cloud_upload_authorized"])

        img_audit: Optional[Dict[str, Any]] = None
        if local_image_path is not None:
            img_audit = verify_image_integrity(local_image_path)
            if not img_audit["valid"]:
                raise ValueError(f"Image integrity check failed: {img_audit['issues']}")
            record.image_sha256 = img_audit["image_sha256"]
            if img_audit["resolution"]:
                record.image_resolution = (int(img_audit["resolution"][0]), int(img_audit["resolution"][1]))

        audit = validate_ground_truth_record(record)
        if any("forbidden_model_prediction" in e for e in audit["errors"]):
            raise ValueError("Refused record: model predictions cannot backfill true_height_cm.")
        if any("privacy_violation" in e for e in audit["errors"]):
            raise ValueError(f"Refused record due to privacy violation: {audit['errors']}")

        self._records[record.sample_id] = record
        return {"record_audit": audit, "image_integrity": img_audit}

    def update_consent(
        self,
        person_id: str,
        new_consent_status: str,
        cloud_upload_authorized: bool = False,
    ) -> Dict[str, Any]:
        """Update subject consent status across registry and all linked records."""
        ts = datetime.now(timezone.utc).isoformat()
        if person_id in self._subjects:
            self._subjects[person_id]["consent_status"] = new_consent_status
            self._subjects[person_id]["cloud_upload_authorized"] = bool(cloud_upload_authorized)
            self._subjects[person_id]["consent_updated_at_utc"] = ts
        updated_samples = []
        for sid, rec in self._records.items():
            if rec.person_id == person_id:
                rec.consent_status = new_consent_status
                rec.consent_timestamp_utc = ts
                rec.cloud_upload_authorized = bool(cloud_upload_authorized)
                updated_samples.append(sid)
        self._audit_log.append({
            "event": "update_consent",
            "person_id": person_id,
            "new_consent_status": new_consent_status,
            "cloud_upload_authorized": bool(cloud_upload_authorized),
            "updated_records": len(updated_samples),
            "timestamp_utc": ts,
        })
        return {"person_id": person_id, "updated_records": updated_samples, "consent_status": new_consent_status}

    def revoke_and_delete_subject(self, person_id: str) -> Dict[str, Any]:
        """Honor right-to-erasure: purge all records, physical sessions, and subject registry entries."""
        removed_records = [sid for sid, r in self._records.items() if r.person_id == person_id]
        for sid in removed_records:
            del self._records[sid]
        removed_sessions = [sess_id for sess_id, s in self._sessions.items() if s.person_id == person_id]
        for sess_id in removed_sessions:
            del self._sessions[sess_id]
        existed = self._subjects.pop(person_id, None) is not None
        self._audit_log.append({
            "event": "revoke_and_delete_subject",
            "person_id": person_id,
            "removed_records_count": len(removed_records),
            "removed_sessions_count": len(removed_sessions),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        })
        return {
            "person_id": person_id,
            "subject_removed": existed,
            "removed_records": removed_records,
            "removed_sessions": removed_sessions,
        }

    def assert_cloud_upload_allowed(self, sample_id: str) -> bool:
        """Strictly gate cloud transfer: raises PermissionError unless explicitly authorized & consented."""
        if sample_id not in self._records:
            raise KeyError(f"Unknown sample_id '{sample_id}'")
        rec = self._records[sample_id]
        if rec.consent_status not in VALID_CONSENT_FOR_PROCESSING:
            raise PermissionError(f"Cloud upload blocked: consent_status={rec.consent_status}")
        if not rec.cloud_upload_authorized or rec.privacy_local_only:
            raise PermissionError(
                f"Cloud upload blocked for {sample_id}: raw subject data is local-only without explicit cloud authorization."
            )
        return True

    def records_list(self) -> List[GroundTruthRecord]:
        return [self._records[k] for k in sorted(self._records.keys())]

    def dataset_qc_report(self) -> Dict[str, Any]:
        recs = self.records_list()
        manifest_audit = validate_dataset_manifest(recs)
        manifest_audit["dataset_version"] = self.dataset_version
        manifest_audit["registered_subjects"] = len(self._subjects)
        manifest_audit["physical_sessions_count"] = len(self._sessions)
        return manifest_audit

    def compute_dataset_sha256_manifest(self) -> Dict[str, Any]:
        """Compute deterministic SHA-256 digests over all anonymized records and linked image hashes."""
        recs = self.records_list()
        per_record_sha: Dict[str, str] = {}
        for r in recs:
            canon = json.dumps(r.to_dict(), sort_keys=True, ensure_ascii=False)
            per_record_sha[r.sample_id] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
        master_payload = json.dumps(
            {
                "dataset_version": self.dataset_version,
                "record_hashes": per_record_sha,
                "image_hashes": {r.sample_id: r.image_sha256 for r in recs},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        dataset_sha256 = hashlib.sha256(master_payload.encode("utf-8")).hexdigest()
        return {
            "dataset_version": self.dataset_version,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "record_count": len(recs),
            "dataset_sha256": dataset_sha256,
            "per_record_sha256": per_record_sha,
            "per_image_sha256": {r.sample_id: r.image_sha256 for r in recs},
        }

    def verify_dataset_sha256_manifest(self, expected_manifest: Dict[str, Any]) -> Dict[str, Any]:
        """Verify dataset integrity against a previously sealed SHA-256 manifest."""
        current = self.compute_dataset_sha256_manifest()
        mismatched = []
        exp_map = expected_manifest.get("per_record_sha256") or {}
        cur_map = current["per_record_sha256"]
        for sid in sorted(set(exp_map.keys()) | set(cur_map.keys())):
            if exp_map.get(sid) != cur_map.get(sid):
                mismatched.append(sid)
        return {
            "integrity_ok": bool(
                current["dataset_sha256"] == expected_manifest.get("dataset_sha256") and len(mismatched) == 0
            ),
            "expected_dataset_sha256": expected_manifest.get("dataset_sha256"),
            "current_dataset_sha256": current["dataset_sha256"],
            "mismatched_sample_ids": mismatched,
        }

    def export_sanitized_bundle(self, output_dir: str | Path) -> Dict[str, Any]:
        """Export anonymized dataset JSON + SHA-256 checksum manifest (blocks PII & withdrawn records)."""
        recs = self.records_list()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        audit = GroundTruthCaptureKit.export_manifest_json(recs, str(out / "ground_truth_manifest.json"))
        sha_manifest = self.compute_dataset_sha256_manifest()
        (out / "dataset_integrity_sha256.json").write_text(
            json.dumps(sha_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return {
            "manifest_file": "ground_truth_manifest.json",
            "integrity_file": "dataset_integrity_sha256.json",
            "dataset_sha256": sha_manifest["dataset_sha256"],
            "audit_summary": {k: v for k, v in audit.items() if k != "per_record_audits"},
        }


class GroundTruthCaptureKit:
    """Self-capture Mode A calibration target generator & on-site capture QA inspector."""

    @staticmethod
    def generate_aruco_calibration_sheet(
        output_path: Optional[str] = None,
        marker_ids: Tuple[int, ...] = (0, 1, 2, 3),
        marker_size_cm: float = 20.0,
        dpi: int = 150,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Render a printable DICT_4X4_50 ArUco calibration sheet with explicit cm scale bar."""
        px_per_cm = dpi / 2.54
        marker_px = max(120, int(round(marker_size_cm * px_per_cm)))
        margin_px = max(40, int(round(3.0 * px_per_cm)))
        gap_px = max(30, int(round(2.5 * px_per_cm)))
        cols = 2
        rows = max(1, (len(marker_ids) + 1) // 2)
        w = margin_px * 2 + cols * marker_px + (cols - 1) * gap_px
        h = margin_px * 2 + rows * marker_px + (rows - 1) * gap_px + int(round(3.5 * px_per_cm))
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for idx, mid in enumerate(marker_ids):
            r, c = divmod(idx, cols)
            x0 = margin_px + c * (marker_px + gap_px)
            y0 = margin_px + r * (marker_px + gap_px)
            marker_img = cv2.aruco.generateImageMarker(aruco_dict, int(mid), marker_px)
            canvas[y0 : y0 + marker_px, x0 : x0 + marker_px] = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)
            cv2.putText(
                canvas,
                f"DICT_4X4_50 ID={mid} | {marker_size_cm:.1f}x{marker_size_cm:.1f} cm",
                (x0, y0 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (30, 30, 30),
                1,
                cv2.LINE_AA,
            )

        bar_px = int(round(10.0 * px_per_cm))
        by = h - int(round(1.6 * px_per_cm))
        bx = margin_px
        cv2.rectangle(canvas, (bx, by), (bx + bar_px, by + 18), (0, 0, 0), -1)
        cv2.putText(
            canvas,
            f"VERIFY PRINT SCALE: Bar must measure EXACTLY 10.0 cm ({dpi} DPI)",
            (bx, by - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 180),
            1,
            cv2.LINE_AA,
        )

        meta = {
            "dictionary": "DICT_4X4_50",
            "marker_ids": list(marker_ids),
            "marker_size_cm": float(marker_size_cm),
            "dpi": int(dpi),
            "marker_size_px": int(marker_px),
            "image_shape": [int(h), int(w)],
        }
        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), canvas)
            meta["output_path"] = out.name
        return canvas, meta

    @staticmethod
    def generate_checkerboard_pattern(
        output_path: Optional[str] = None,
        inner_corners: Tuple[int, int] = (9, 6),
        square_size_cm: float = 2.5,
        dpi: int = 150,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Render a printable checkerboard target for OpenCV camera intrinsics calibration."""
        px_per_cm = dpi / 2.54
        sq_px = max(32, int(round(square_size_cm * px_per_cm)))
        cols = inner_corners[0] + 1
        rows = inner_corners[1] + 1
        border = sq_px
        w = cols * sq_px + 2 * border
        h = rows * sq_px + 2 * border
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        for r in range(rows):
            for c in range(cols):
                if (r + c) % 2 == 0:
                    x0 = border + c * sq_px
                    y0 = border + r * sq_px
                    canvas[y0 : y0 + sq_px, x0 : x0 + sq_px] = 0
        cv2.putText(
            canvas,
            f"Checkerboard {inner_corners[0]}x{inner_corners[1]} inner | square={square_size_cm:.2f}cm ({dpi}DPI)",
            (border, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (40, 40, 40),
            1,
            cv2.LINE_AA,
        )
        meta = {
            "inner_corners": list(inner_corners),
            "square_size_cm": float(square_size_cm),
            "dpi": int(dpi),
            "square_size_px": int(sq_px),
            "image_shape": [int(h), int(w)],
        }
        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), canvas)
            meta["output_path"] = out.name
        return canvas, meta

    @staticmethod
    def inspect_capture_readiness(
        image_bgr: np.ndarray,
        expected_aruco_size_cm: Optional[float] = 20.0,
        camera_matrix: Optional[np.ndarray] = None,
        dist_coeffs: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Run automated on-site capture QA (sharpness, exposure, ArUco detection & pose sanity)."""
        h, w = image_bgr.shape[:2]
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        mean_luma = float(gray.mean())
        issues: List[str] = []

        if min(w, h) < 720:
            issues.append(f"resolution_too_low({w}x{h}_min_720p_recommended)")
        if sharpness < 60.0:
            issues.append(f"image_blurry(laplacian_var={sharpness:.1f}<60)")
        if mean_luma < 45.0:
            issues.append(f"underexposed(luma={mean_luma:.1f}<45)")
        elif mean_luma > 225.0:
            issues.append(f"overexposed(luma={mean_luma:.1f}>225)")

        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        try:
            params = cv2.aruco.DetectorParameters()
            detector = cv2.aruco.ArucoDetector(aruco_dict, params)
            corners, ids, _ = detector.detectMarkers(gray)
        except AttributeError:
            params = cv2.aruco.DetectorParameters_create()
            corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

        aruco_info: Dict[str, Any] = {"detected_count": 0, "marker_ids": [], "min_marker_px": 0.0}
        if ids is not None and len(ids) > 0:
            aruco_info["detected_count"] = int(len(ids))
            aruco_info["marker_ids"] = [int(i) for i in ids.flatten().tolist()]
            side_lengths = []
            for c_arr in corners:
                pts = c_arr.reshape(4, 2)
                for k in range(4):
                    side_lengths.append(float(np.linalg.norm(pts[(k + 1) % 4] - pts[k])))
            aruco_info["min_marker_px"] = round(float(min(side_lengths)), 2)
            if aruco_info["min_marker_px"] < 40.0:
                issues.append(f"aruco_marker_too_small({aruco_info['min_marker_px']}px<40px)")

            if camera_matrix is not None and expected_aruco_size_cm:
                pts = corners[0].reshape(4, 2).astype(np.float64)
                side = float(expected_aruco_size_cm) / 100.0
                obj = np.array(
                    [[0.0, 0.0, 0.0], [side, 0.0, 0.0], [side, side, 0.0], [0.0, side, 0.0]],
                    dtype=np.float64,
                )
                K = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
                D = np.zeros((4, 1), dtype=np.float64) if dist_coeffs is None else np.asarray(dist_coeffs, dtype=np.float64)
                n_sol, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, pts, K, D, flags=cv2.SOLVEPNP_IPPE)
                best_sol = None
                for k_i in range(int(n_sol)):
                    rv, tv = rvecs[k_i], tvecs[k_i]
                    if float(tv[2, 0]) <= 0.0:
                        continue
                    proj, _ = cv2.projectPoints(obj, rv, tv, K, D)
                    rep = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - pts, axis=1)))
                    if best_sol is None or rep < best_sol[0]:
                        best_sol = (rep, rv, tv)
                if best_sol is not None:
                    reproj, rvec, tvec = best_sol
                    R_m, _ = cv2.Rodrigues(rvec)
                    normal_tilt_deg = float(np.degrees(np.arccos(np.clip(abs(R_m[2, 2]), 0.0, 1.0))))
                    aruco_info["pnp_distance_m"] = round(float(np.linalg.norm(tvec)), 4)
                    aruco_info["pnp_reprojection_px"] = round(reproj, 4)
                    aruco_info["marker_tilt_deg"] = round(normal_tilt_deg, 2)
                    if normal_tilt_deg > 35.0:
                        issues.append(f"aruco_tilt_too_steep({normal_tilt_deg:.1f}deg>35deg)")
        elif expected_aruco_size_cm is not None:
            issues.append("expected_aruco_marker_not_detected")

        return {
            "resolution": [int(w), int(h)],
            "sharpness_laplacian_var": round(sharpness, 2),
            "mean_luminance": round(mean_luma, 2),
            "aruco": aruco_info,
            "capture_ready": len(issues) == 0,
            "issues": issues,
        }

    @staticmethod
    def export_manifest_json(records: List[GroundTruthRecord], output_path: str) -> Dict[str, Any]:
        """Validate & save anonymized manifest JSON (blocks PII, withdrawn consent & model-backfilled GT)."""
        audit = validate_dataset_manifest(records)
        blocked_ids = [
            r["sample_id"]
            for r in audit["per_record_audits"]
            if any(
                ("privacy_violation" in e) or ("consent_withdrawn" in e) or ("forbidden_model_prediction" in e)
                for e in r["errors"]
            )
        ]
        if blocked_ids:
            raise ValueError(
                f"Privacy/governance guard blocked export for samples: {blocked_ids}"
            )
        payload = {
            "schema_version": "0.5.0",
            "audit_summary": {k: v for k, v in audit.items() if k != "per_record_audits"},
            "records": [r.to_dict() for r in records],
        }
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit
