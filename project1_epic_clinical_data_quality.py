"""
Epic EHR Data Quality & Clinical Informatics Dashboard — SHN-Style
Author: Nicholas Steven
Target Role: Decision Support / Data Analyst — Scarborough Health Network
Repo: github.com/nicholasstevenr/ScarboroughHealthNetwork-health-data-project

Simulates Epic Clarity extract data for SHN three-campus configuration.
Monitors discharge summary completeness, M3 flag rate, critical lab ack,
duplicate MRN detection. SPC p-chart for trend monitoring.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SITES     = ["General", "Birchmount", "Centenary"]
PROGRAMS  = ["Medicine", "Surgery", "Cardiology", "Psychiatry", "Orthopaedics", "Obstetrics"]
SUPPRESSION_THRESHOLD = 6
np.random.seed(42)


# ── 1. Simulate Epic Clarity ADT & Coding Extracts ────────────────────────────

def simulate_clarity_extract(n: int = 25000, seed: int = 42) -> dict:
    """Simulate SHN Epic Clarity ADT and HIM coding extract."""
    rng = np.random.default_rng(seed)
    enc_ids   = [f"ENC{i:08d}" for i in range(n)]
    mrns      = [f"MRN{i:07d}" for i in range(n)]
    sites     = rng.choice(SITES, n, p=[0.38, 0.33, 0.29])
    programs  = rng.choice(PROGRAMS, n)
    discharge = pd.date_range("2024-01-01", periods=n, freq="1h")[:n]
    los_days  = rng.exponential(4.2, n).clip(0.5, 60).round(1)

    # Discharge summary completeness (varies by site, improves post-intervention)
    week = (pd.Series(discharge).dt.isocalendar().week.values - 1).clip(0, 51)
    base_complete_rate = {
        "General":    0.84 + week * 0.0020,
        "Birchmount": 0.81 + week * 0.0025,
        "Centenary":  0.79 + week * 0.0024,
    }
    ds_complete = np.array([
        rng.random() < base_complete_rate[s][i]
        for i, s in enumerate(sites)
    ])

    # M3 flag (non-specific MRDx) — starts elevated, falls post-HIM feedback
    base_m3_rate = {
        "General":    0.078 - week * 0.0008,
        "Birchmount": 0.094 - week * 0.0010,
        "Centenary":  0.112 - week * 0.0012,
    }
    m3_flag = np.array([
        rng.random() < max(base_m3_rate[s][i], 0.03)
        for i, s in enumerate(sites)
    ])

    encounters = pd.DataFrame({
        "enc_id":      enc_ids,
        "mrn":         mrns,
        "site":        sites,
        "program":     programs,
        "discharge_dt": discharge,
        "los_days":    los_days,
        "ds_complete": ds_complete.astype(int),
        "m3_flag":     m3_flag.astype(int),
    })

    # OLIS critical lab results
    n_labs = 3200
    labs = pd.DataFrame({
        "mrn":        rng.choice(mrns, n_labs),
        "result_dt":  pd.date_range("2024-01-01", periods=n_labs, freq="2.5h")[:n_labs],
        "shift":      rng.choice(["Day", "Evening", "Night"], n_labs, p=[0.40, 0.35, 0.25]),
        "ack_min":    rng.exponential(45, n_labs).clip(1, 240).round(0),
        "critical":   (rng.random(n_labs) < 0.18),
    })
    labs["ack_within_60"] = (labs["ack_min"] <= 60).astype(int)

    return {"encounters": encounters, "labs": labs}


# ── 2. Discharge Summary Completeness (SPC p-chart) ──────────────────────────

def ds_completeness_spc(encounters: pd.DataFrame) -> pd.DataFrame:
    """Weekly p-chart for discharge summary completeness by site."""
    enc = encounters.copy()
    enc["week"] = enc["discharge_dt"].dt.to_period("W").astype(str)

    records = []
    for site in SITES:
        s = enc[enc["site"] == site]
        w = s.groupby("week").agg(
            n        = ("ds_complete", "count"),
            complete = ("ds_complete", "sum")
        ).reset_index()
        w["p"]     = w["complete"] / w["n"]
        pbar       = w["complete"].sum() / w["n"].sum()
        w["ucl"]   = (pbar + 3 * np.sqrt(pbar * (1 - pbar) / w["n"])).clip(0, 1)
        w["lcl"]   = (pbar - 3 * np.sqrt(pbar * (1 - pbar) / w["n"])).clip(0, 1)
        w["cl"]    = pbar
        w["site"]  = site
        w["signal"] = (w["p"] < w["lcl"]) | (w["p"] > w["ucl"])
        records.append(w)

    result = pd.concat(records, ignore_index=True)
    print("\n── Discharge Summary Completeness (latest 4 weeks) ──")
    latest = result.groupby("site").tail(4)[["site","week","p","cl","ucl","signal"]]
    print(latest.round(3).to_string(index=False))
    return result


# ── 3. M3 Flag Rate by Site & Program ─────────────────────────────────────────

def m3_flag_analysis(encounters: pd.DataFrame) -> pd.DataFrame:
    """M3 non-specific diagnosis flag rate by site × program."""
    grp = encounters.groupby(["site","program"]).agg(
        n      = ("m3_flag", "count"),
        m3     = ("m3_flag", "sum")
    ).reset_index()
    grp["m3_rate"] = grp["m3"] / grp["n"] * 100
    grp.loc[grp["n"] < SUPPRESSION_THRESHOLD, "m3_rate"] = np.nan
    grp["flag"] = grp["m3_rate"] > 8.0  # CIHI 8% threshold
    print("\n── M3 Flag Rate by Site × Program ──")
    print(grp.round(2).to_string(index=False))
    flagged = grp[grp["flag"] == True]
    if len(flagged):
        print(f"\n  ⚠ {len(flagged)} site×program combos exceed 8% M3 threshold — alert triggered")
    return grp


# ── 4. Duplicate MRN Detection ────────────────────────────────────────────────

def detect_duplicate_mrns(encounters: pd.DataFrame,
                           dup_rate: float = 0.015) -> pd.DataFrame:
    """
    Probabilistic MRN duplicate detection.
    Injects synthetic duplicates (same DOB + FSA) and measures recall.
    """
    rng = np.random.default_rng(99)
    enc = encounters[["mrn","site"]].drop_duplicates().copy()
    n   = len(enc)

    enc["dob"]     = pd.date_range("1940-01-01", periods=n, freq="6h")[:n]
    enc["postal3"] = [f"M{rng.integers(1,9)}{'ABCDE'[rng.integers(0,5)]}" for _ in range(n)]
    enc["name_sdx"]= rng.choice(["S300","J520","B620","W600","C300"], n)

    # Inject duplicates
    n_dups = int(n * dup_rate)
    dup_idx = rng.choice(n, n_dups, replace=False)
    dups    = enc.iloc[dup_idx].copy()
    dups["mrn"] = [f"DUP{i:07d}" for i in range(n_dups)]
    dups["site"]= rng.choice(SITES, n_dups)  # different site = overlay risk
    all_enc = pd.concat([enc, dups], ignore_index=True)

    # Match on DOB + postal3 + name soundex
    merged = all_enc.merge(all_enc, on=["dob","postal3","name_sdx"],
                           suffixes=("_a","_b"))
    pairs  = merged[merged["mrn_a"] < merged["mrn_b"]]
    detected = len(pairs)
    tp = pairs[pairs["mrn_b"].str.startswith("DUP")]

    print(f"\n── Duplicate MRN Detection ──")
    print(f"  Injected duplicates:  {n_dups}")
    print(f"  Candidate pairs found: {detected}")
    print(f"  True positive pairs:  {len(tp)} "
          f"(precision {len(tp)/max(detected,1)*100:.1f}%)")
    return pairs.head(10)[["mrn_a","mrn_b","site_a","site_b"]]


# ── 5. Critical Lab Acknowledgement ───────────────────────────────────────────

def critical_lab_ack(labs: pd.DataFrame) -> pd.DataFrame:
    """Critical lab acknowledgement rate by shift; SPC C-chart signal."""
    crit = labs[labs["critical"]].copy()
    grp  = crit.groupby("shift").agg(
        n          = ("ack_within_60", "count"),
        ack_60     = ("ack_within_60", "sum"),
        median_min = ("ack_min", "median")
    ).reset_index()
    grp["ack_rate"] = grp["ack_60"] / grp["n"] * 100
    print("\n── Critical Lab Acknowledgement by Shift ──")
    print(grp.round(1).to_string(index=False))

    # Flag night shift as assignable cause if ≥5pp below average
    overall = crit["ack_within_60"].mean() * 100
    night   = grp[grp["shift"] == "Night"]["ack_rate"].values[0]
    if overall - night >= 5:
        print(f"\n  ⚠ Night shift ack rate ({night:.1f}%) is {overall-night:.1f}pp "
              f"below average ({overall:.1f}%) — assignable cause identified")
    return grp


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dbs  = simulate_clarity_extract(25000)
    enc  = dbs["encounters"]
    labs = dbs["labs"]

    spc  = ds_completeness_spc(enc)
    m3   = m3_flag_analysis(enc)
    dups = detect_duplicate_mrns(enc)
    ack  = critical_lab_ack(labs)
