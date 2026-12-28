"""Real Height Measurement Dataset Manager.

Enforces:
1. All 12 required metrology fields (nullable when genuinely unavailable; zero fabricated labels).
2. Strict person_id-level isolation across train / val / test splits (raises DataLeakageError).
3. Full provenance tracking: data_source, license, annotation_basis, and split assignment.
4. Separation of labeled ground-truth height samples vs unlabeled real-world CV evaluation samples.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple


class DataLeakageError(ValueError):
    """Raised when the same person_id appears in more than one dataset split."""


@dataclass
class HeightDatasetRecord:
    """Single sample record in the independent HeightVision metrology dataset."""

    # Mandatory 12 fields from Phase 01 Section 3
    image_id: str
    person_id: str
    actual_height_cm: Optional[float] = None         # MUST be None if true height is unknown!
    camera_distance: Optional[float] = None          # meters
    camera_height: Optional[float] = None            # meters
    camera_angle: Optional[float] = None             # pitch degrees (+up, -down)
    reference_object: Optional[str] = None           # a4_paper, bank_card, door_frame, ruler_100cm, checkerboard, custom, None
    reference_size: Optional[Dict[str, float]] = None  # e.g., {"width_cm": 21.0, "height_cm": 29.7}
    body_pose: Optional[str] = None                  # standing_straight, leaning_bending, crouching, sitting, tiptoe
    occlusion_level: Optional[str] = None            # none, light, moderate, heavy
    image_resolution: Optional[List[int]] = None     # [width, height]
    measurement_condition: Optional[str] = None      # indoor_calibrated, outdoor_tilted, multi_person_depth_diff, etc.

    # Provenance, storage, and split isolation metadata
    image_path: str = ""
    split: str = "unassigned"                        # train, val, test, unassigned
    data_source: str = ""                            # e.g., coco_val2017, self_collected_stadiometer, pinhole_calibrated_bench
    license: str = ""
    annotation_basis: str = ""                       # e.g., stadiometer_tape_measurement, exact_pinhole_3d_projection, unlabeled_visual_only
    camera_intrinsics: Optional[Dict[str, Any]] = None
    reference_corners_xy: Optional[List[List[float]]] = None
    notes: str = ""

    def has_ground_truth_height(self) -> bool:
        return self.actual_height_cm is not None and self.actual_height_cm > 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HeightDatasetRecord":
        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


class HeightDatasetManager:
    """Manages dataset records, person-disjoint splits, JSON/SQLite export, and provenance checks."""

    VALID_SPLITS = {"train", "val", "test", "unassigned"}

    def __init__(self, records: Optional[List[HeightDatasetRecord]] = None) -> None:
        self._records: List[HeightDatasetRecord] = []
        if records:
            for r in records:
                self.add_record(r)

    @property
    def records(self) -> List[HeightDatasetRecord]:
        return list(self._records)

    def add_record(self, record: HeightDatasetRecord) -> None:
        if record.split not in self.VALID_SPLITS:
            raise ValueError(f"Invalid split '{record.split}'. Must be one of {self.VALID_SPLITS}.")
        if record.actual_height_cm is not None and not (40.0 <= record.actual_height_cm <= 260.0):
            raise ValueError(
                f"Physically implausible actual_height_cm={record.actual_height_cm} for {record.image_id}"
            )
        if not record.data_source or not record.annotation_basis:
            raise ValueError(
                f"Record {record.image_id}/{record.person_id} must document data_source and annotation_basis."
            )
        self._records.append(record)
        self.validate_no_person_leakage()

    def validate_no_person_leakage(self) -> Dict[str, Set[str]]:
        """Ensure zero person_id overlap across train, val, and test partitions."""
        split_persons: Dict[str, Set[str]] = {"train": set(), "val": set(), "test": set()}
        for rec in self._records:
            if rec.split in split_persons:
                split_persons[rec.split].add(rec.person_id)

        pairs = [("train", "val"), ("train", "test"), ("val", "test")]
        for a, b in pairs:
            overlap = split_persons[a].intersection(split_persons[b])
            if overlap:
                raise DataLeakageError(
                    f"Person ID leakage detected between '{a}' and '{b}' splits: {sorted(overlap)}"
                )
        return split_persons

    def assign_person_disjoint_splits(
        self,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        seed: str = "heightvision_phase01",
    ) -> Dict[str, int]:
        """Deterministically partition unique person_ids into train/val/test with zero identity leakage."""
        if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
            raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

        unique_persons = sorted({r.person_id for r in self._records})

        def _hash_key(pid: str) -> str:
            return hashlib.sha256(f"{seed}:{pid}".encode("utf-8")).hexdigest()

        ordered = sorted(unique_persons, key=_hash_key)
        n = len(ordered)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        elif n == 2:
            n_train, n_val = 1, 0
        elif n == 1:
            n_train, n_val = 0, 0

        person_to_split: Dict[str, str] = {}
        for idx, pid in enumerate(ordered):
            if idx < n_train:
                person_to_split[pid] = "train"
            elif idx < n_train + n_val:
                person_to_split[pid] = "val"
            else:
                person_to_split[pid] = "test"

        counts = {"train": 0, "val": 0, "test": 0}
        for rec in self._records:
            rec.split = person_to_split[rec.person_id]
            counts[rec.split] += 1

        self.validate_no_person_leakage()
        return counts

    def get_split(self, split: str, require_height_label: bool = False) -> List[HeightDatasetRecord]:
        out = [r for r in self._records if r.split == split]
        if require_height_label:
            out = [r for r in out if r.has_ground_truth_height()]
        return out

    def get_labeled_records(self) -> List[HeightDatasetRecord]:
        return [r for r in self._records if r.has_ground_truth_height()]

    def get_unlabeled_records(self) -> List[HeightDatasetRecord]:
        return [r for r in self._records if not r.has_ground_truth_height()]

    def summary(self) -> Dict[str, Any]:
        split_persons = self.validate_no_person_leakage()
        labeled = self.get_labeled_records()
        unlabeled = self.get_unlabeled_records()
        sources: Dict[str, int] = {}
        conditions: Dict[str, int] = {}
        for r in self._records:
            sources[r.data_source] = sources.get(r.data_source, 0) + 1
            cond = r.measurement_condition or "unspecified"
            conditions[cond] = conditions.get(cond, 0) + 1
        return {
            "total_records": len(self._records),
            "unique_persons": len({r.person_id for r in self._records}),
            "labeled_height_records": len(labeled),
            "unlabeled_visual_records": len(unlabeled),
            "splits_record_counts": {
                s: sum(1 for r in self._records if r.split == s) for s in ["train", "val", "test", "unassigned"]
            },
            "splits_unique_persons": {k: len(v) for k, v in split_persons.items()},
            "person_leakage_verified_zero": True,
            "sources": sources,
            "measurement_conditions": conditions,
        }

    def save_json(self, path: str | Path) -> Path:
        self.validate_no_person_leakage()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "1.0",
            "summary": self.summary(),
            "records": [r.to_dict() for r in self._records],
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load_json(cls, path: str | Path) -> "HeightDatasetManager":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        records = [HeightDatasetRecord.from_dict(r) for r in data.get("records", [])]
        return cls(records=records)

    def save_sqlite(self, db_path: str | Path) -> Path:
        self.validate_no_person_leakage()
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p))
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS height_dataset (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_id TEXT NOT NULL,
                    person_id TEXT NOT NULL,
                    actual_height_cm REAL,
                    camera_distance REAL,
                    camera_height REAL,
                    camera_angle REAL,
                    reference_object TEXT,
                    reference_size_json TEXT,
                    body_pose TEXT,
                    occlusion_level TEXT,
                    image_resolution_json TEXT,
                    measurement_condition TEXT,
                    image_path TEXT,
                    split TEXT NOT NULL,
                    data_source TEXT NOT NULL,
                    license TEXT,
                    annotation_basis TEXT NOT NULL,
                    camera_intrinsics_json TEXT,
                    reference_corners_json TEXT,
                    notes TEXT,
                    UNIQUE(image_id, person_id)
                )
                """
            )
            cur.execute("DELETE FROM height_dataset")
            for r in self._records:
                cur.execute(
                    """
                    INSERT INTO height_dataset (
                        image_id, person_id, actual_height_cm, camera_distance, camera_height,
                        camera_angle, reference_object, reference_size_json, body_pose,
                        occlusion_level, image_resolution_json, measurement_condition,
                        image_path, split, data_source, license, annotation_basis,
                        camera_intrinsics_json, reference_corners_json, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        r.image_id,
                        r.person_id,
                        r.actual_height_cm,
                        r.camera_distance,
                        r.camera_height,
                        r.camera_angle,
                        r.reference_object,
                        json.dumps(r.reference_size) if r.reference_size is not None else None,
                        r.body_pose,
                        r.occlusion_level,
                        json.dumps(r.image_resolution) if r.image_resolution is not None else None,
                        r.measurement_condition,
                        r.image_path,
                        r.split,
                        r.data_source,
                        r.license,
                        r.annotation_basis,
                        json.dumps(r.camera_intrinsics) if r.camera_intrinsics is not None else None,
                        json.dumps(r.reference_corners_xy) if r.reference_corners_xy is not None else None,
                        r.notes,
                    ),
                )
            conn.commit()
        finally:
            conn.close()
        return p
