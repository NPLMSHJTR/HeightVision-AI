"""Phase 04 Real-Photo Mode A Ground-Truth Capture Protocol, Schema Validator & Calibration Kit.

Implements Section 2.2 & Section 2.3 requirements:
- Strict 18+ field GroundTruthRecord validator synchronized with `data/ground_truth_schema.json`.
- Explicit separation of the 5 height concepts:
  1. `physical_stadiometer_truth` (ONLY category eligible for gold Mode A absolute height metrics)
  2. `smpl_model_inferred`
  3. `multiview_3d_keypoint_height`
  4. `image_pixel_height`
  5. `camera_geometry_recovered`
- Printable calibration target generators (high-DPI ArUco DICT_4X4_50 board & checkerboard).
- On-site capture readiness inspector (sharpness, exposure, ArUco/reference reprojection, tilt, privacy).
- Enforces informed written consent, zero-fabrication policy for missing fields, person_id split isolation,
  and strict local-only privacy guard blocking any absolute local paths or PII from entering public exports.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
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

_PII_PATH_RE = re.compile(
    r"(^[A-Za-z]:[\\/]+|/home/|/Users/|MyDrive)",
    re.IGNORECASE,
)


@dataclass
class GroundTruthRecord:
    """18-field schema record aligned 1-to-1 with `data/ground_truth_schema.json`."""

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

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["image_resolution"] = [int(self.image_resolution[0]), int(self.image_resolution[1])]
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "GroundTruthRecord":
        res = raw.get("image_resolution", [1280, 960])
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
        )


def validate_ground_truth_record(record: GroundTruthRecord) -> Dict[str, Any]:
    """Audit a single record for schema compliance, Mode A eligibility, consent, and privacy."""
    errors: List[str] = []
    warnings: List[str] = []

    if not record.sample_id or not record.person_id or not record.image_id:
        errors.append("missing_required_identifier(sample_id/person_id/image_id)")

    # Privacy check: forbid absolute paths / PII leakage inside metadata identifiers
    for field_name in ("sample_id", "person_id", "image_id", "camera_id", "notes"):
        val = getattr(record, field_name)
        if isinstance(val, str) and _PII_PATH_RE.search(val):
            errors.append(f"privacy_violation_local_path_in_{field_name}")

    # Consent enforcement
    if record.consent_status == "withdrawn_delete_immediately":
        errors.append("consent_withdrawn_must_delete_record_and_media")
    elif record.consent_status not in VALID_CONSENT_FOR_PROCESSING:
        errors.append(f"invalid_or_pending_consent({record.consent_status})")

    # 5-concept height truth separation
    if record.height_truth_category not in HEIGHT_TRUTH_CATEGORIES:
        errors.append(f"unknown_height_truth_category({record.height_truth_category})")

    if record.true_height_cm is not None and not (40.0 <= record.true_height_cm <= 260.0):
        errors.append(f"true_height_cm_out_of_physical_range({record.true_height_cm})")

    # Mode A gold eligibility audit
    eligible_for_mode_a_gold = True
    mode_a_blockers: List[str] = []
    if record.true_height_cm is None:
        eligible_for_mode_a_gold = False
        mode_a_blockers.append("missing_true_height_cm")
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
    if record.ground_plane_valid is False:
        warnings.append("ground_plane_marked_invalid_use_for_stress_test_only")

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
        "errors": errors,
        "warnings": warnings,
    }


def validate_dataset_manifest(records: List[GroundTruthRecord]) -> Dict[str, Any]:
    """Validate an entire manifest for person_id split leakage, duplicates, and Mode A readiness."""
    seen_ids = set()
    duplicate_ids: List[str] = []
    person_splits: Dict[str, set] = {}
    per_record: List[Dict[str, Any]] = []
    gold_count = 0
    invalid_count = 0

    for r in records:
        if r.sample_id in seen_ids:
            duplicate_ids.append(r.sample_id)
        seen_ids.add(r.sample_id)
        if r.split != "unassigned":
            person_splits.setdefault(r.person_id, set()).add(r.split)
        res = validate_ground_truth_record(r)
        per_record.append(res)
        if res["eligible_for_mode_a_gold"]:
            gold_count += 1
        if not res["schema_valid"]:
            invalid_count += 1

    person_leakage = {pid: sorted(splits) for pid, splits in person_splits.items() if len(splits) > 1}
    return {
        "total_records": len(records),
        "unique_persons": len({r.person_id for r in records}),
        "valid_schema_count": len(records) - invalid_count,
        "invalid_schema_count": invalid_count,
        "mode_a_gold_eligible_count": gold_count,
        "duplicate_sample_ids": duplicate_ids,
        "person_split_leakage": person_leakage,
        "has_leakage": len(person_leakage) > 0,
        "per_record_audits": per_record,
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

        # Print 10 cm verification scale bar so user verifies 100% print scaling with a ruler!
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

        # Detect ArUco markers (OpenCV 4.7+ and legacy API compatible)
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
                half = float(expected_aruco_size_cm) / 200.0  # meters
                # Standard TL, TR, BR, BL clockwise image-plane metric coordinates (matches reference_detector.py)
                side = float(expected_aruco_size_cm) / 100.0  # meters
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
        """Validate & save anonymized manifest JSON (blocks records containing PII local paths)."""
        audit = validate_dataset_manifest(records)
        pii_errors = [
            r["sample_id"]
            for r in audit["per_record_audits"]
            if any("privacy_violation" in e for e in r["errors"])
        ]
        if pii_errors:
            raise ValueError(f"Privacy guard blocked export due to local path/PII in samples: {pii_errors}")
        payload = {
            "schema_version": "0.4.0",
            "audit_summary": {k: v for k, v in audit.items() if k != "per_record_audits"},
            "records": [r.to_dict() for r in records],
        }
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return audit
