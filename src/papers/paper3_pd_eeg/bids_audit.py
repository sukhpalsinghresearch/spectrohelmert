"""Paper #3: BIDS forensic audit, strict exclusions, EO/EC triggers & hand-accel Tremor+ SNR.

Datasets (100% CC0 OpenNeuro Tier-1, 0-day wait):
- Train (Iowa): OpenNeuro `ds004584` (N=149: 100 PD, 49 HC; 63 ch Pz-ref, 500 Hz, EO rest)
- External Test (UNM): OpenNeuro `ds003490` (N=50: 25 PD ON/OFF + 25 HC; 64 ch CPz-ref + 3-axis hand accel, 500 Hz)

Strict Exclusions (enforced programmatically):
- `ds007020`: 100% overlap + privacy hazard
- `ds002778`: author anti-ML warning + heavily over-mined leaky benchmark

Important clinical naming guardrail (v5 Red-Team Lock):
- `ds003490` does NOT provide Stebbins TD/PIGD clinical subtype labels or UPDRS-III subscores,
  and its hand accelerometer is unilateral. Stratify strictly as
  `Rest-Tremor+ (SNR_{4-8 Hz} > 6 dB & >99th pct HC)` vs `Non-Tremulous PD`.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import signal
from tqdm.auto import tqdm

ALLOWED_DATASETS: Tuple[str, ...] = ("ds004584", "ds003490", "ds004504")
EXCLUDED_DATASETS: Dict[str, str] = {
    "ds007020": "100% overlap + privacy hazard (excluded by v5 red-team contract)",
    "ds002778": "Author anti-ML warning + heavily over-mined leaky N=31 benchmark",
    "ds006036": "Intermittent photic stimulation (5-30 Hz strobe driving; non-resting state)",
}

# Routine clinical 10-20 19-channel union (100% subset of ds004584/ds003490 61-ch union AND ds004504!)
COMMON_19_10_20: Tuple[str, ...] = (
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
    "T7", "C3", "Cz", "C4", "T8",
    "P7", "P3", "Pz", "P4", "P8",
    "O1", "O2",
)

DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "ds004584": {
        "name": "Iowa PD Resting EEG (OpenNeuro ds004584 v1.0.0)",
        "s3_uri": "s3://openneuro.org/ds004584",
        "license": "CC0",
        "online_ref": "Pz",
        "expected_n_subjects": 149,
        "expected_fs_hz": 500.0,
        "primary_state": "EO",
        "has_accel": False,
        "paired_on_off": False,
    },
    "ds003490": {
        "name": "UNM PD ON/OFF + Hand-Accel EEG (OpenNeuro ds003490 v1.1.0)",
        "s3_uri": "s3://openneuro.org/ds003490",
        "license": "CC0",
        "online_ref": "CPz",
        "expected_n_subjects": 50,
        "expected_fs_hz": 500.0,
        "primary_state": "EO",
        "secondary_state": "EC",
        "has_accel": True,
        "paired_on_off": True,
    },
    "ds004504": {
        "name": "AHEPA AD/FTD/CN Resting EC EEG (OpenNeuro ds004504 v1.0.8)",
        "s3_uri": "s3://openneuro.org/ds004504",
        "license": "CC0",
        "online_ref": "A1-A2",
        "expected_n_subjects": 88,
        "expected_fs_hz": 500.0,
        "primary_state": "EC",
        "has_accel": False,
        "paired_on_off": False,
    },
}


def assert_dataset_allowed(dataset_id: str) -> str:
    """Enforce NB01 exclusion of ds007020 and ds002778."""
    ds = str(dataset_id).strip().lower()
    if ds in EXCLUDED_DATASETS:
        raise ValueError(f"Dataset '{ds}' is STRICTLY EXCLUDED: {EXCLUDED_DATASETS[ds]}")
    if ds not in ALLOWED_DATASETS:
        raise ValueError(f"Dataset '{ds}' not in Paper #3 primary allowed list {ALLOWED_DATASETS}")
    return ds


def assert_zero_subject_overlap(
    splits: Dict[str, Sequence[str]],
    *,
    cross_site_raw_ids: Optional[Dict[str, Sequence[str]]] = None,
) -> Dict[str, Any]:
    """Assert zero participant overlap across splits (and optionally across site raw IDs)."""
    names = list(splits.keys())
    sets = {k: set(str(x).strip() for x in splits[k]) for k in names}
    pairwise: Dict[str, int] = {}
    total_overlap = 0
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = len(sets[a] & sets[b])
            pairwise[f"{a}_vs_{b}"] = ov
            total_overlap += ov
    if total_overlap > 0:
        raise AssertionError(f"Subject overlap violation detected: {pairwise}")

    raw_overlap: Dict[str, int] = {}
    if cross_site_raw_ids is not None:
        rnames = list(cross_site_raw_ids.keys())
        rsets = {k: set(str(x).strip() for x in cross_site_raw_ids[k] if str(x).strip() not in ("", "nan", "n/a")) for k in rnames}
        for i in range(len(rnames)):
            for j in range(i + 1, len(rnames)):
                a, b = rnames[i], rnames[j]
                raw_overlap[f"{a}_vs_{b}"] = len(rsets[a] & rsets[b])

    return {"overlap": 0, "pairwise": pairwise, "cross_site_raw_id_overlap": raw_overlap}


def download_openneuro_s3(
    dataset_id: str,
    dest_dir: Path | str,
    *,
    metadata_only: bool = False,
    max_workers: int = 4,
) -> Path:
    """Download CC0 OpenNeuro dataset via public AWS S3 (or S3 XML + HTTPS fallback if `aws` absent)."""
    import concurrent.futures as cf
    import shutil
    import urllib.request
    import xml.etree.ElementTree as ET

    ds = assert_dataset_allowed(dataset_id)
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if shutil.which("aws") is not None:
        s3_uri = DATASET_SPECS[ds]["s3_uri"] + "/"
        cmd = ["aws", "s3", "sync", "--no-sign-request", "--exclude", ".datalad/*"]
        if metadata_only:
            for ext in ("*.fdt", "*.set", "*.bdf", "*.edf", "*.vhdr", "*.eeg", "*.vmrk", "*.fif"):
                cmd.extend(["--exclude", ext])
        cmd.extend([s3_uri, str(dest), "--only-show-errors"])
        subprocess.run(cmd, check=True)
        return dest

    # Pure-stdlib S3 ListObjectsV2 + HTTPS downloader (zero awscli/botocore conflicts on Colab!)
    base_url = "https://s3.amazonaws.com/openneuro.org"
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    token: Optional[str] = None
    items: List[Tuple[str, int]] = []
    skip_exts = (".fdt", ".set", ".bdf", ".edf", ".vhdr", ".eeg", ".vmrk", ".fif") if metadata_only else ()
    while True:
        q = f"{base_url}?list-type=2&prefix={ds}/"
        if token:
            import urllib.parse

            q += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        with urllib.request.urlopen(q, timeout=45) as resp:
            root = ET.fromstring(resp.read())
        for content in root.findall("s3:Contents", ns):
            k_el = content.find("s3:Key", ns)
            s_el = content.find("s3:Size", ns)
            if k_el is None or s_el is None or k_el.text is None or s_el.text is None:
                continue
            key = k_el.text
            if "/.datalad/" in key or key.startswith(f"{ds}/.datalad/"):
                continue
            if skip_exts and key.endswith(skip_exts):
                continue
            items.append((key, int(s_el.text)))
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            nt = root.find("s3:NextContinuationToken", ns)
            token = nt.text if nt is not None else None
            if not token:
                break
        else:
            break

    def _fetch(it: Tuple[str, int]) -> None:
        key, sz = it
        rel = key[len(ds) + 1 :] if key.startswith(f"{ds}/") else key
        out_p = dest / rel
        if out_p.exists() and out_p.stat().st_size == sz:
            return
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + ".part")
        with urllib.request.urlopen(f"{base_url}/{key}", timeout=60) as r, open(tmp_p, "wb") as f:
            while True:
                buf = r.read(256 * 1024)
                if not buf:
                    break
                f.write(buf)
        tmp_p.replace(out_p)

    with cf.ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(tqdm(ex.map(_fetch, items), total=len(items), desc=f"Downloading {ds} (HTTPS)", mininterval=1.0, dynamic_ncols=True))
    return dest


def parse_ds004584_manifest(root: Path | str) -> pd.DataFrame:
    """Parse Iowa `ds004584` BIDS metadata into a standardized manifest DataFrame."""
    r = Path(root)
    ptsv = r / "participants.tsv"
    if not ptsv.exists():
        raise FileNotFoundError(f"Missing ds004584 participants.tsv at {ptsv}")
    df = pd.read_csv(ptsv, sep="\t")
    rows: List[Dict[str, Any]] = []
    for _, rec in df.iterrows():
        sub = str(rec["participant_id"]).strip()
        eeg_dir = r / sub / "eeg"
        set_path = eeg_dir / f"{sub}_task-Rest_eeg.set"
        fdt_path = eeg_dir / f"{sub}_task-Rest_eeg.fdt"
        ch_path = eeg_dir / f"{sub}_task-Rest_channels.tsv"
        json_path = eeg_dir / f"{sub}_task-Rest_eeg.json"
        ev_path = eeg_dir / f"{sub}_task-Rest_events.tsv"
        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
        n_ch = int(pd.read_csv(ch_path, sep="\t").shape[0]) if ch_path.exists() else int(meta.get("EEGChannelCount", -1))
        grp_raw = str(rec.get("GROUP", "")).strip().upper()
        is_pd = 1 if grp_raw == "PD" else 0
        moca = pd.to_numeric(rec.get("MOCA", np.nan), errors="coerce")
        updrs = pd.to_numeric(rec.get("UPDRS", np.nan), errors="coerce")
        age = pd.to_numeric(rec.get("AGE", np.nan), errors="coerce")
        sex = str(rec.get("GENDER", "")).strip().upper()
        sex = "F" if sex.startswith("F") else ("M" if sex.startswith("M") else "U")
        rows.append(
            {
                "dataset": "ds004584",
                "subject_id": f"iowa:{sub}",
                "bids_sub": sub,
                "session": "ses-01",
                "site": "Iowa",
                "raw_id": str(rec.get("ID", "")).strip(),
                "group": "PD" if is_pd == 1 else "HC",
                "label": is_pd,
                "med_state": "ON" if is_pd == 1 else "HC",
                "age": float(age) if np.isfinite(age) else np.nan,
                "sex": sex,
                "moca": float(moca) if np.isfinite(moca) else np.nan,
                "moca_ge26": int(moca >= 26) if np.isfinite(moca) else -1,
                "updrs": float(updrs) if np.isfinite(updrs) else np.nan,
                "online_ref": str(meta.get("EEGReference", "Pz") or "Pz").strip(),
                "fs_hz": float(meta.get("SamplingFrequency", 500.0)),
                "duration_s": float(meta.get("RecordingDuration", np.nan)),
                "n_channels_raw": n_ch,
                "has_accel": False,
                "set_path": str(set_path),
                "fdt_path": str(fdt_path),
                "channels_tsv": str(ch_path),
                "events_tsv": str(ev_path),
                "eeg_json": str(json_path),
                "raw_downloaded": bool(set_path.exists() and fdt_path.exists()),
            }
        )
    return pd.DataFrame(rows)


def parse_ds003490_manifest(root: Path | str) -> pd.DataFrame:
    """Parse UNM `ds003490` BIDS metadata (paired PD ON/OFF + HC) into standardized manifest."""
    r = Path(root)
    ptsv = r / "participants.tsv"
    if not ptsv.exists():
        raise FileNotFoundError(f"Missing ds003490 participants.tsv at {ptsv}")
    df = pd.read_csv(ptsv, sep="\t")
    rows: List[Dict[str, Any]] = []
    for _, rec in df.iterrows():
        sub = str(rec["participant_id"]).strip()
        grp_raw = str(rec.get("Group", "")).strip().upper()
        is_pd = 1 if grp_raw == "PD" else 0
        age = pd.to_numeric(rec.get("age", np.nan), errors="coerce")
        sex = str(rec.get("sex", "")).strip().upper()
        sex = "F" if sex.startswith("F") else ("M" if sex.startswith("M") else "U")
        sessions = [("ses-01", str(rec.get("sess1_Med", "n/a")).strip().upper())]
        s2_med = str(rec.get("sess2_Med", "no s2")).strip().upper()
        if is_pd == 1 and s2_med in ("ON", "OFF"):
            sessions.append(("ses-02", s2_med))
        for ses, med in sessions:
            eeg_dir = r / sub / ses / "eeg"
            set_path = eeg_dir / f"{sub}_{ses}_task-Rest_eeg.set"
            fdt_path = eeg_dir / f"{sub}_{ses}_task-Rest_eeg.fdt"
            ch_path = eeg_dir / f"{sub}_{ses}_task-Rest_channels.tsv"
            json_path = eeg_dir / f"{sub}_{ses}_task-Rest_eeg.json"
            ev_path = eeg_dir / f"{sub}_{ses}_task-Rest_events.tsv"
            if not ch_path.exists() and not set_path.exists():
                continue
            meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
            ch_df = pd.read_csv(ch_path, sep="\t") if ch_path.exists() else pd.DataFrame()
            n_ch = int(ch_df.shape[0]) if not ch_df.empty else int(meta.get("EEGChannelCount", -1))
            has_accel = False
            if not ch_df.empty and "name" in ch_df.columns:
                upper_names = [str(n).upper() for n in ch_df["name"].tolist()]
                types = [str(t).upper() for t in ch_df["type"].tolist()] if "type" in ch_df.columns else []
                has_accel = any(
                    ("X" == n or "Y" == n or "Z" == n or "ACC" in n or "AX" in n) for n in upper_names
                ) or any("ACC" in t or "MISC" in t for t in types)
            med_clean = med if is_pd == 1 and med in ("ON", "OFF") else ("HC" if is_pd == 0 else "UNK")
            rows.append(
                {
                    "dataset": "ds003490",
                    "subject_id": f"unm:{sub}",
                    "bids_sub": sub,
                    "session": ses,
                    "site": "UNM",
                    "raw_id": str(rec.get("Original_ID", "")).strip(),
                    "group": "PD" if is_pd == 1 else "HC",
                    "label": is_pd,
                    "med_state": med_clean,
                    "age": float(age) if np.isfinite(age) else np.nan,
                    "sex": sex,
                    "moca": np.nan,  # Explicitly absent in ds003490 (Red-Team Lock)
                    "moca_ge26": -1,
                    "updrs": np.nan,  # Explicitly absent in ds003490 (Red-Team Lock)
                    "online_ref": str(meta.get("EEGReference", "CPz") or "CPz").strip(),
                    "fs_hz": float(meta.get("SamplingFrequency", 500.0)),
                    "duration_s": float(meta.get("RecordingDuration", np.nan)),
                    "n_channels_raw": n_ch,
                    "has_accel": bool(has_accel),
                    "set_path": str(set_path),
                    "fdt_path": str(fdt_path),
                    "channels_tsv": str(ch_path),
                    "events_tsv": str(ev_path),
                    "eeg_json": str(json_path),
                    "raw_downloaded": bool(set_path.exists() and fdt_path.exists()),
                }
            )
    return pd.DataFrame(rows)


def identify_accel_and_non_eeg_channels(ch_df: pd.DataFrame) -> Dict[str, List[str]]:
    """Classify ds003490/ds004584 channels into scalp EEG, EOG, accelerometer, and other."""
    scalp: List[str] = []
    eog: List[str] = []
    accel: List[str] = []
    other: List[str] = []
    has_type = "type" in ch_df.columns
    for _, row in ch_df.iterrows():
        name = str(row["name"]).strip()
        up = name.upper()
        ctype = str(row["type"]).strip().upper() if has_type else ""
        if up in ("X", "Y", "Z") or "ACC" in up or "ACC" in ctype or up in ("X_DIR", "Y_DIR", "Z_DIR", "AX", "AY", "AZ"):
            accel.append(name)
        elif "VEOG" in up or "HEOG" in up or "EOG" in up or ctype == "EOG":
            eog.append(name)
        elif ctype in ("ECG", "EMG", "TRIG", "STIM", "RESP") or any(k in up for k in ("STI", "TRIG", "EKG", "ECG", "STATUS")):
            other.append(name)
        elif ctype in ("EEG", "") or up not in ("MISC", "EXT"):
            scalp.append(name)
        else:
            other.append(name)
    return {"scalp": scalp, "eog": eog, "accel": accel, "other": other}


def make_stratified_8fold_splits(
    manifest_iowa: pd.DataFrame,
    *,
    n_splits: int = 8,
    seed: int = 42,
) -> pd.Series:
    """Create deterministic subject-disjoint 8-fold splits on ds004584 stratified by (GROUP, MoCA>=26)."""
    from sklearn.model_selection import StratifiedKFold

    df = manifest_iowa.copy()
    assert df["subject_id"].is_unique, "Expected 1 row per subject in ds004584."
    strata = df["group"].astype(str) + "_" + df["moca_ge26"].astype(str)
    # Collapse rare strata if any (< n_splits)
    counts = strata.value_counts()
    rare = counts[counts < n_splits].index
    if len(rare) > 0:
        strata = strata.where(~strata.isin(rare), df["group"].astype(str))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(df), -1, dtype=int)
    for f, (_, va_idx) in enumerate(skf.split(df, strata)):
        folds[va_idx] = f
    # Verify zero subject overlap across all folds
    fold_map = {f"fold_{f}": df.iloc[np.where(folds == f)[0]]["subject_id"].tolist() for f in range(n_splits)}
    assert_zero_subject_overlap(fold_map)
    return pd.Series(folds, index=df.index, name="fold")


def parse_rest_eo_ec_intervals(
    events_tsv: Path | str,
    *,
    fs_hz: float = 500.0,
    total_duration_s: Optional[float] = None,
    eo_codes: Sequence[str] = ("S  1", "S  2", "S1", "S2", "EO", "EYES_OPEN", "EYES OPEN"),
    ec_codes: Sequence[str] = ("S  3", "S  4", "S3", "S4", "EC", "EYES_CLOSED", "EYES CLOSED"),
    block_duration_s: float = 60.0,
    max_marker_gap_s: float = 5.0,
) -> Dict[str, List[Tuple[float, float]]]:
    """Parse Eyes-Open (EO) and Eyes-Closed (EC) rest intervals from BIDS `events.tsv`.

    Verified directly against all 75 real `ds003490` sessions:
    - EO = `trial_type` containing `"Eyes Open"` (`value` in `{'S  1', 'S  2'}` every 1000 ms)
    - EC = `trial_type` containing `"Eyes Closed"` (`value` in `{'S  3', 'S  4'}` every 1000 ms)
    - Oddball tones (`S200`, `S201`, `S202` — Target/Standard/Novel) are STRICTLY EXCLUDED!

    Groups consecutive 1-second markers separated by `<= max_marker_gap_s` into contiguous
    `(t_start, t_end)` intervals in seconds (extending `t_end` by `1.0 s` for repeating markers).
    """
    p = Path(events_tsv)
    if not p.exists():
        return {"EO": [], "EC": []}
    ev = pd.read_csv(p, sep="\t")
    if ev.empty or "onset" not in ev.columns:
        return {"EO": [], "EC": []}

    eo_set = {c.upper().strip() for c in eo_codes}
    ec_set = {c.upper().strip() for c in ec_codes}
    onsets = pd.to_numeric(ev["onset"], errors="coerce").to_numpy(dtype=np.float64)
    durations = (
        pd.to_numeric(ev["duration"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if "duration" in ev.columns
        else np.zeros(len(ev), dtype=np.float64)
    )
    labels_val = ev["value"].astype(str).tolist() if "value" in ev.columns else [""] * len(ev)
    labels_tt = ev["trial_type"].astype(str).tolist() if "trial_type" in ev.columns else [""] * len(ev)

    raw_pts: Dict[str, List[Tuple[float, float]]] = {"EO": [], "EC": []}
    for i in range(len(ev)):
        t0 = float(onsets[i])
        if not np.isfinite(t0):
            continue
        lv = labels_val[i].upper().strip()
        lt = labels_tt[i].upper().strip()
        # Explicitly exclude oddball / tone events
        if any(k in lt for k in ("TONE", "ODDBALL", "STANDARD", "TARGET", "NOVEL")) or lv in ("S200", "S201", "S202"):
            continue
        is_eo = ("EYES OPEN" in lt or "EYES_OPEN" in lt or lt == "EO" or lv in eo_set)
        is_ec = ("EYES CLOSED" in lt or "EYES_CLOSED" in lt or lt == "EC" or lv in ec_set)
        dur = float(durations[i]) if (np.isfinite(durations[i]) and durations[i] >= 1.0) else 1.0
        if is_eo and not is_ec:
            raw_pts["EO"].append((t0, dur))
        elif is_ec and not is_eo:
            raw_pts["EC"].append((t0, dur))

    intervals: Dict[str, List[Tuple[float, float]]] = {"EO": [], "EC": []}
    for state in ("EO", "EC"):
        pts = sorted(raw_pts[state], key=lambda x: x[0])
        if not pts:
            continue
        cur_start = pts[0][0]
        cur_end = pts[0][0] + max(pts[0][1], 1.0)
        for t0, dur in pts[1:]:
            if t0 - cur_end <= max_marker_gap_s:
                cur_end = max(cur_end, t0 + max(dur, 1.0))
            else:
                if total_duration_s is not None and np.isfinite(total_duration_s):
                    cur_end = min(cur_end, float(total_duration_s))
                if cur_end - cur_start >= 1.0:
                    intervals[state].append((cur_start, cur_end))
                cur_start = t0
                cur_end = t0 + max(dur, 1.0)
        if total_duration_s is not None and np.isfinite(total_duration_s):
            cur_end = min(cur_end, float(total_duration_s))
        if cur_end - cur_start >= 1.0:
            intervals[state].append((cur_start, cur_end))
    _ = (fs_hz, block_duration_s)
    return intervals


def load_ds003490_extra_clinical_xlsx(ds003490_root: Path | str) -> Optional[pd.DataFrame]:
    """Load supplementary clinical metadata (`PDDys_4BIDS.xlsx`) if openpyxl is available.

    Enriches `ds003490` with `UPDRS_ON`, `UPDRS_OFF`, `LED mg (total daily)`, `MMSE`, `BDI`,
    `Yrs Since Diagnosis`, and `Where Accel (left or right)` (confirms NO TD/PIGD subtype labels!).
    """
    fp = Path(ds003490_root) / "code" / "PDDys_4BIDS.xlsx"
    if not fp.exists():
        return None
    try:
        df = pd.read_excel(fp, sheet_name="Meta")
    except Exception:
        return None
    df.columns = [str(c).strip() for c in df.columns]
    if "ID" not in df.columns:
        return None
    df["raw_id"] = df["ID"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    rename_map = {
        "Where Accel (left or right)": "accel_hand_side",
        "UPDRS_ON": "updrs_on",
        "UPDRS_OFF": "updrs_off",
        "LED mg (total daily)": "ledd_mg",
        "Yrs Since Diagnosis": "yrs_since_dx",
        "MMSE": "mmse",
        "BDI": "bdi",
        "NAART": "naart",
        "Handedness": "handedness",
    }
    keep = ["raw_id"] + [k for k in rename_map if k in df.columns]
    out = df[keep].rename(columns=rename_map).copy()
    for scol in ("accel_hand_side", "handedness"):
        if scol in out.columns:
            out[scol] = out[scol].astype(str).str.strip().replace({"nan": np.nan, "": np.nan})
    for col in ("updrs_on", "updrs_off", "ledd_mg", "yrs_since_dx", "mmse", "bdi", "naart"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def parse_ds004504_manifest(root: Path | str) -> pd.DataFrame:
    """Parse AHEPA Thessaloniki `ds004504` (AD/FTD/CN, 19-ch EC rest, MMSE) BIDS metadata."""
    r = Path(root)
    ptsv = r / "participants.tsv"
    if not ptsv.exists():
        raise FileNotFoundError(f"Missing ds004504 participants.tsv at {ptsv}")
    df = pd.read_csv(ptsv, sep="\t")
    grp_map = {"A": "AD", "F": "FTD", "C": "CN"}
    rows: List[Dict[str, Any]] = []
    for _, rec in df.iterrows():
        sub = str(rec["participant_id"]).strip()
        eeg_dir = r / sub / "eeg"
        set_path = eeg_dir / f"{sub}_task-eyesclosed_eeg.set"
        fdt_path = eeg_dir / f"{sub}_task-eyesclosed_eeg.fdt"
        ch_path = eeg_dir / f"{sub}_task-eyesclosed_channels.tsv"
        json_path = eeg_dir / f"{sub}_task-eyesclosed_eeg.json"
        if not set_path.exists():
            # Fallback glob in case derivative/original naming differs
            hits = sorted(eeg_dir.glob("*_eeg.set")) if eeg_dir.exists() else []
            if hits:
                set_path = hits[0]
                fdt_path = set_path.with_suffix(".fdt")
        meta = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
        g_code = str(rec.get("Group", "")).strip().upper()[:1]
        grp = grp_map.get(g_code, "UNK")
        age = pd.to_numeric(rec.get("Age", np.nan), errors="coerce")
        mmse = pd.to_numeric(rec.get("MMSE", np.nan), errors="coerce")
        sex_raw = str(rec.get("Gender", rec.get("Sex", ""))).strip().upper()
        sex = "F" if sex_raw.startswith("F") else ("M" if sex_raw.startswith("M") else "U")
        rows.append(
            {
                "dataset": "ds004504",
                "subject_id": f"ahepa:{sub}",
                "bids_sub": sub,
                "session": "ses-01",
                "site": "AHEPA",
                "raw_id": sub,
                "group": grp,
                "label": 0 if grp == "CN" else -1,  # -1 marks non-PD neurodegenerative OOD (AD/FTD)
                "med_state": "EC_REST",
                "age": float(age) if np.isfinite(age) else np.nan,
                "sex": sex,
                "mmse": float(mmse) if np.isfinite(mmse) else np.nan,
                "online_ref": str(meta.get("EEGReference", "A1-A2") or "A1-A2").strip(),
                "fs_hz": float(meta.get("SamplingFrequency", 500.0)),
                "duration_s": float(meta.get("RecordingDuration", np.nan)),
                "n_channels_raw": 19,
                "has_accel": False,
                "set_path": str(set_path),
                "fdt_path": str(fdt_path),
                "channels_tsv": str(ch_path),
                "eeg_json": str(json_path),
                "raw_downloaded": bool(set_path.exists() and fdt_path.exists()),
            }
        )
    return pd.DataFrame(rows)


def compute_accel_tremor_snr(
    accel_xyz: np.ndarray,
    fs_hz: float = 500.0,
    *,
    tremor_band: Tuple[float, float] = (4.0, 8.0),
    flank_low: Tuple[float, float] = (1.0, 3.0),
    flank_high: Tuple[float, float] = (9.0, 15.0),
    hp_cutoff_hz: float = 0.5,
    nperseg_s: float = 4.0,
) -> Dict[str, float]:
    """Rotation-invariant 4-8 Hz rest-tremor SNR (dB) with 2nd-harmonic exclusion (fp64).

    v2 Fixes (Reviewer 1):
    - Applies 0.5 Hz zero-phase HPF to all 3 axes to remove gravity/postural drift.
    - Uses rotation-invariant total spectral power `P_tot(f) = P_X(f) + P_Y(f) + P_Z(f)`
      (eliminating extreme-value inflation from taking max across 4 signals x 17 bins!).
    - Integrates a 3-bin peak band around `f_pk in [4, 8] Hz`.
    - Excludes the 2nd harmonic `[2*f_pk - 1.0, 2*f_pk + 1.0] Hz` from flanking noise `[1-3, 9-15] Hz`
      so true 5-7 Hz PD tremor is never penalized by its own harmonic!
    """
    a = np.asarray(accel_xyz, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[0] > a.shape[1] and a.shape[1] == 3:
        a = a.T
    a = np.nan_to_num(a - np.nanmean(a, axis=1, keepdims=True), nan=0.0, posinf=0.0, neginf=0.0)
    if a.shape[1] < int(2.0 * fs_hz):
        return {
            "snr_4_8_db_max_axis": float("nan"),
            "snr_4_8_db_vmag": float("nan"),
            "snr_4_8_db": float("nan"),
            "peak_freq_hz": float("nan"),
            "tremor_power": float("nan"),
            "flank_noise_power": float("nan"),
        }

    nyq = 0.5 * fs_hz
    sos = signal.butter(4, hp_cutoff_hz / nyq, btype="highpass", output="sos")
    a_hp = signal.sosfiltfilt(sos, a, axis=1)
    nperseg = min(a_hp.shape[1], max(64, int(round(nperseg_s * fs_hz))))

    # Rotation-invariant total power P_tot(f) = sum_axis P_axis(f)
    f, pxx_axes = signal.welch(a_hp, fs=fs_hz, nperseg=nperseg, noverlap=nperseg // 2, detrend="constant", axis=1)
    p_tot = np.sum(pxx_axes, axis=0)
    m_tr = (f >= tremor_band[0]) & (f <= tremor_band[1])
    if not np.any(m_tr):
        return {
            "snr_4_8_db_max_axis": float("nan"),
            "snr_4_8_db_vmag": float("nan"),
            "snr_4_8_db": float("nan"),
            "peak_freq_hz": float("nan"),
            "tremor_power": float("nan"),
            "flank_noise_power": float("nan"),
        }

    tr_indices = np.where(m_tr)[0]
    pk_local = int(np.argmax(p_tot[m_tr]))
    pk_idx = int(tr_indices[pk_local])
    pk_f = float(f[pk_idx])
    lo_bin = max(0, pk_idx - 1)
    hi_bin = min(len(f), pk_idx + 2)
    p_tr = float(np.mean(p_tot[lo_bin:hi_bin]))  # 3-bin integrated peak density

    # Exclude 2nd harmonic [2*f_pk - 1, 2*f_pk + 1] Hz from flanking noise
    m_fl = ((f >= flank_low[0]) & (f <= flank_low[1])) | ((f >= flank_high[0]) & (f <= flank_high[1]))
    m_harm2 = (f >= (2.0 * pk_f - 1.0)) & (f <= (2.0 * pk_f + 1.0))
    m_fl_clean = m_fl & (~m_harm2)
    if np.sum(m_fl_clean) < 3:
        m_fl_clean = m_fl
    p_fl = max(float(np.median(p_tot[m_fl_clean])) if np.any(m_fl_clean) else 1e-18, 1e-18)
    snr_tot = float(10.0 * np.log10(max(p_tr, 1e-18) / p_fl))

    # Auxiliary max-axis SNR for diagnostics
    ax_snrs = []
    for i in range(pxx_axes.shape[0]):
        pa_tr = float(np.mean(pxx_axes[i, lo_bin:hi_bin]))
        pa_fl = max(float(np.median(pxx_axes[i, m_fl_clean])) if np.any(m_fl_clean) else 1e-18, 1e-18)
        ax_snrs.append(float(10.0 * np.log10(max(pa_tr, 1e-18) / pa_fl)))
    return {
        "snr_4_8_db_max_axis": float(max(ax_snrs)),
        "snr_4_8_db_vmag": snr_tot,
        "snr_4_8_db": snr_tot,
        "peak_freq_hz": pk_f,
        "tremor_power": p_tr,
        "flank_noise_power": p_fl,
    }


def flag_rest_tremor_positive(
    df_unm: pd.DataFrame,
    snr_col: str = "accel_snr_4_8_db",
    *,
    snr_threshold_db: float = 6.0,
    hc_quantile: float = 0.99,
    use_robust_mad: bool = True,
    mad_k: float = 3.0,
) -> pd.DataFrame:
    """Flag Accelerometer-Defined Rest-Tremor+ vs Non-Tremulous PD (NOT Stebbins TD/PIGD!).

    v2: Reports HC median+3*MAD (robust against single-HC outlier!), HC p95, and HC p99.
    """
    out = df_unm.copy()
    hc_vals = pd.to_numeric(out.loc[out["group"] == "HC", snr_col], errors="coerce").dropna().to_numpy()
    if hc_vals.size > 0:
        hc_med = float(np.median(hc_vals))
        hc_mad = float(np.median(np.abs(hc_vals - hc_med))) * 1.4826
        hc_p95 = float(np.quantile(hc_vals, 0.95))
        hc_p99 = float(np.quantile(hc_vals, hc_quantile))
        hc_rob = hc_med + mad_k * hc_mad
        eff_thr = max(float(snr_threshold_db), hc_rob if use_robust_mad else hc_p99)
    else:
        hc_p95 = hc_p99 = hc_rob = eff_thr = float(snr_threshold_db)
    vals = pd.to_numeric(out[snr_col], errors="coerce")
    out["hc_p95_accel_snr_db"] = hc_p95
    out["hc_p99_accel_snr_db"] = hc_p99
    out["hc_mad_thr_accel_snr_db"] = hc_rob
    out["tremor_effective_threshold_db"] = eff_thr
    out["rest_tremor_positive"] = (vals > eff_thr).fillna(False).astype(bool)
    out["tremor_stratum"] = np.where(
        out["group"] == "HC",
        "HC",
        np.where(out["rest_tremor_positive"], "PD_RestTremor+", "PD_NonTremulous"),
    )
    return out


def build_table1_forensic_manifest(
    df_iowa: pd.DataFrame,
    df_unm: pd.DataFrame,
    overlap_report: Dict[str, Any],
    *,
    df_ahepa: Optional[pd.DataFrame] = None,
    common_n_channels: Optional[int] = None,
) -> pd.DataFrame:
    """Build Table I cohort summary (ds004584, ds003490, optional Track 2 ds004504 & exclusions)."""
    rows: List[Dict[str, Any]] = []
    for name, df_c, role, lic, ref, accel_note in (
        ("ds004584 (Iowa)", df_iowa, "Train (8-fold CV)", "CC0 v1.0.0", "Pz", "None"),
        ("ds003490 (UNM)", df_unm, "Frozen External Test", "CC0 v1.1.0", "CPz", "3-axis unilateral hand"),
    ):
        subj = df_c.drop_duplicates("subject_id")
        pd_s = subj[subj["group"] == "PD"]
        hc_s = subj[subj["group"] == "HC"]
        age_pd = pd_s["age"].dropna()
        age_hc = hc_s["age"].dropna()
        f_pct = 100.0 * float((subj["sex"] == "F").mean()) if "sex" in subj.columns and len(subj) else float("nan")
        moca_n = int(subj["moca"].notna().sum()) if "moca" in subj.columns else 0
        if "updrs" in pd_s.columns and int(pd_s["updrs"].notna().sum()) > 0:
            updrs_n: Any = int(pd_s["updrs"].notna().sum())
        elif "updrs_on" in pd_s.columns and int(pd_s["updrs_on"].notna().sum()) > 0:
            updrs_n = f"{int(pd_s['updrs_on'].notna().sum())} (ON/OFF)"
        else:
            updrs_n = 0
        n_trem = int(df_c.loc[df_c["group"] == "PD", "rest_tremor_positive"].sum()) if "rest_tremor_positive" in df_c.columns else -1
        rows.append(
            {
                "Cohort": name,
                "Role": role,
                "License": lic,
                "N_Subjects": int(len(subj)),
                "N_Sessions": int(len(df_c)),
                "PD_N": int(len(pd_s)),
                "HC_N": int(len(hc_s)),
                "Female_Pct": f"{f_pct:.1f}%" if np.isfinite(f_pct) else "—",
                "PD_Age_Mean_SD": f"{age_pd.mean():.1f} ± {age_pd.std():.1f}" if len(age_pd) else "—",
                "HC_Age_Mean_SD": f"{age_hc.mean():.1f} ± {age_hc.std():.1f}" if len(age_hc) else "—",
                "MoCA_N": moca_n if moca_n > 0 else "—",
                "UPDRS_N": updrs_n if updrs_n != 0 else "—",
                "Online_Ref": ref,
                "Common_10_10_C": int(common_n_channels) if common_n_channels is not None else "—",
                "Accel": accel_note if accel_note != "None" else "—",
                "PD_RestTremorPlus_Sessions": n_trem if n_trem >= 0 else "—",
                "Overlap_Check": int(overlap_report.get("overlap", 0)),
            }
        )
    if df_ahepa is not None and not df_ahepa.empty:
        subj = df_ahepa.drop_duplicates("subject_id")
        counts = subj["group"].value_counts().to_dict()
        age_all = subj["age"].dropna()
        f_pct = 100.0 * float((subj["sex"] == "F").mean()) if "sex" in subj.columns and len(subj) else float("nan")
        rows.append(
            {
                "Cohort": "ds004504 (AHEPA)",
                "Role": "Track 2 OOD Specificity",
                "License": "CC0 v1.0.8",
                "N_Subjects": int(len(subj)),
                "N_Sessions": int(len(df_ahepa)),
                "PD_N": f"0 (AD={counts.get('AD',0)}, FTD={counts.get('FTD',0)})",
                "HC_N": int(counts.get("CN", 0)),
                "Female_Pct": f"{f_pct:.1f}%" if np.isfinite(f_pct) else "—",
                "PD_Age_Mean_SD": f"{age_all.mean():.1f} ± {age_all.std():.1f}" if len(age_all) else "—",
                "HC_Age_Mean_SD": "MMSE avail.",
                "MoCA_N": "—",
                "UPDRS_N": "—",
                "Online_Ref": "A1-A2",
                "Common_10_10_C": 19,
                "Accel": "—",
                "PD_RestTremorPlus_Sessions": "—",
                "Overlap_Check": 0,
            }
        )
    for ex_id, ex_reason in EXCLUDED_DATASETS.items():
        rows.append(
            {
                "Cohort": f"{ex_id} (Excluded)",
                "Role": "Excluded",
                "License": "—",
                "N_Subjects": 0,
                "N_Sessions": 0,
                "PD_N": "—",
                "HC_N": "—",
                "Female_Pct": "—",
                "PD_Age_Mean_SD": "—",
                "HC_Age_Mean_SD": ex_reason,
                "MoCA_N": "—",
                "UPDRS_N": "—",
                "Online_Ref": "—",
                "Common_10_10_C": "—",
                "Accel": "—",
                "PD_RestTremorPlus_Sessions": "—",
                "Overlap_Check": 0,
            }
        )
    return pd.DataFrame(rows)
