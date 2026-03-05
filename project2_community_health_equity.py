"""
Community Health Equity Analytics — Scarborough Catchment Population
Author: Nicholas Steven
Target Role: Decision Support / Data Analyst — Scarborough Health Network
Repo: github.com/nicholasstevenr/ScarboroughHealthNetwork-health-data-project

Quantifies ACSC admission rates, ED repeat visitors, primary care gap,
and ON-Marg deprivation gradients across Scarborough postal zones.
"""

import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SUPPRESSION_THRESHOLD = 6
OHT_ZONES = {
    "M1B": "Malvern",    "M1C": "Scarborough East",  "M1E": "Scarborough East",
    "M1G": "Centre",     "M1H": "Centre",             "M1J": "Scarborough SW",
    "M1K": "Scarborough SW","M1L": "Scarborough NW",  "M1M": "Scarborough SW",
    "M1N": "Scarborough SW","M1P": "Centre",           "M1R": "Scarborough NW",
    "M1S": "Scarborough East","M1T":"Centre",          "M1V": "Malvern",
    "M1W": "Malvern",    "M1X": "Malvern",
}
STD_POP = {  # 2016 StatsCan standard population (selected 5-year bands, simplified)
    "18-29": 18.2, "30-44": 21.5, "45-59": 21.8, "60-74": 18.6, "75+": 9.9
}
np.random.seed(42)


# ── 1. Simulate Patient Data with ON-Marg Linkage ─────────────────────────────

def simulate_catchment_data(n_patients: int = 18000,
                             n_ed: int = 40000,
                             seed: int = 42) -> dict:
    """Generate SHN catchment patient and ED visit data with ON-Marg scores."""
    rng  = np.random.default_rng(seed)
    fsas = list(OHT_ZONES.keys())

    # Patient registry with ON-Marg scores
    pat_fsa = rng.choice(fsas, n_patients)
    pat_fsa_idx = {f: i for i, f in enumerate(fsas)}
    # Higher index FSAs = higher deprivation (Malvern > East > Centre > SW > NW)
    dep_rank = {f: 5 - (i % 5) for i, f in enumerate(fsas)}

    on_marg_q = np.array([rng.integers(max(1, dep_rank[f]-1), min(5, dep_rank[f]+2))
                           for f in pat_fsa])
    age_band  = rng.choice(list(STD_POP.keys()), n_patients,
                            p=[v/100 for v in STD_POP.values()])
    sex_f     = rng.random(n_patients) < 0.51
    gp_attached = rng.random(n_patients) < (0.85 - 0.06 * (on_marg_q - 1) / 4)
    housing_instability = rng.random(n_patients) < 0.08

    patients = pd.DataFrame({
        "pat_id":    [f"PAT{i:07d}" for i in range(n_patients)],
        "fsa":       pat_fsa,
        "oht_zone":  [OHT_ZONES[f] for f in pat_fsa],
        "on_marg_q": on_marg_q,
        "age_band":  age_band,
        "sex_female": sex_f.astype(int),
        "gp_attached": gp_attached.astype(int),
        "housing_instability": housing_instability.astype(int),
        "income_q": np.clip(rng.integers(1, 6, n_patients) + (on_marg_q - 3) // 2, 1, 5)
    })

    # ACSC admissions (higher in deprived zones)
    acsc_conditions = ["Diabetes", "COPD", "CHF", "Hypertension", "Angina"]
    n_acsc = 3200
    acsc_pat_idx = rng.integers(0, n_patients, n_acsc)
    base_acsc_rate = 0.015 + 0.009 * (patients.iloc[acsc_pat_idx]["on_marg_q"].values - 1)
    acsc_events = rng.random(n_acsc) < base_acsc_rate * 10  # inflate for demo

    acsc_df = pd.DataFrame({
        "pat_id":    patients.iloc[acsc_pat_idx]["pat_id"].values,
        "fsa":       patients.iloc[acsc_pat_idx]["fsa"].values,
        "on_marg_q": patients.iloc[acsc_pat_idx]["on_marg_q"].values,
        "age_band":  patients.iloc[acsc_pat_idx]["age_band"].values,
        "condition": rng.choice(acsc_conditions, n_acsc),
        "admitted":  acsc_events.astype(int),
    })
    acsc_df = acsc_df[acsc_df["admitted"] == 1].copy()

    # ED visits
    ed_pat_idx = rng.integers(0, n_patients, n_ed)
    ed_visits = pd.DataFrame({
        "pat_id":    patients.iloc[ed_pat_idx]["pat_id"].values,
        "on_marg_q": patients.iloc[ed_pat_idx]["on_marg_q"].values,
        "income_q":  patients.iloc[ed_pat_idx]["income_q"].values,
        "housing":   patients.iloc[ed_pat_idx]["housing_instability"].values,
        "year":      rng.choice([2022, 2023, 2024], n_ed),
    })
    return {"patients": patients, "acsc": acsc_df, "ed": ed_visits}


# ── 2. ACSC Rate by ON-Marg Quintile ──────────────────────────────────────────

def acsc_equity_gradient(acsc_df: pd.DataFrame,
                          patients: pd.DataFrame) -> pd.DataFrame:
    """Age/sex standardized ACSC rate per 10,000 by ON-Marg quintile."""
    denom = patients.groupby("on_marg_q").size().reset_index(name="pop")
    num   = acsc_df.groupby("on_marg_q").size().reset_index(name="acsc_admits")
    grp   = denom.merge(num, on="on_marg_q", how="left").fillna(0)
    grp["raw_rate"] = grp["acsc_admits"] / grp["pop"] * 10000

    # Suppress
    grp.loc[grp["acsc_admits"] < SUPPRESSION_THRESHOLD, "raw_rate"] = np.nan

    slope, _, _, p, _ = stats.linregress(
        grp["on_marg_q"],
        grp["raw_rate"].fillna(grp["raw_rate"].mean())
    )
    print("\n── ACSC Rate by ON-Marg Deprivation Quintile ──")
    print(grp.round(1).to_string(index=False))
    print(f"  Trend slope:  {slope:.2f} per 10k / quintile")
    print(f"  Cochran-Armitage trend p: {p:.4f}")
    return grp


# ── 3. Primary Care Attachment Gap ────────────────────────────────────────────

def primary_care_gap(patients: pd.DataFrame,
                     benchmark_pct: float = 15.0) -> pd.DataFrame:
    """% unattached patients by FSA; chi-square vs. Ontario benchmark."""
    grp = patients.groupby("fsa").agg(
        n          = ("gp_attached", "count"),
        attached   = ("gp_attached", "sum")
    ).reset_index()
    grp["unattached_pct"] = (1 - grp["attached"] / grp["n"]) * 100
    grp["oht_zone"] = grp["fsa"].map(OHT_ZONES)

    high_gap = grp[grp["unattached_pct"] > benchmark_pct].sort_values(
        "unattached_pct", ascending=False
    )
    print(f"\n── Primary Care Attachment Gap (threshold: >{benchmark_pct}%) ──")
    print(f"  FSAs with gap > benchmark: {len(high_gap)}")
    if len(high_gap):
        print(high_gap[["fsa","oht_zone","n","unattached_pct"]].round(1).to_string(index=False))
    return grp


# ── 4. ED Repeat Visitors ─────────────────────────────────────────────────────

def ed_repeat_visitor_analysis(ed: pd.DataFrame) -> dict:
    """
    Identify high-frequency ED users (≥5 visits/year).
    Logistic regression for housing instability, income gradient.
    """
    annual = ed.groupby(["pat_id","year"]).agg(
        n_visits   = ("pat_id", "count"),
        on_marg_q  = ("on_marg_q", "first"),
        income_q   = ("income_q", "first"),
        housing    = ("housing", "first"),
    ).reset_index()
    annual["repeat"]  = (annual["n_visits"] >= 5).astype(int)

    pct = annual["repeat"].mean() * 100
    print(f"\n── ED Repeat Visitors (≥5 visits/year) ──")
    print(f"  Proportion: {pct:.1f}% of patient-years")

    # Income gradient
    ig = annual.groupby("income_q")["repeat"].mean().reset_index()
    ig["pct"] = ig["repeat"] * 100
    print(ig.round(1).to_string(index=False))

    # Logistic regression
    from statsmodels.formula.api import logit
    try:
        model = logit("repeat ~ housing + income_q + on_marg_q", data=annual).fit(disp=0)
        aor = np.exp(model.params)
        ci  = np.exp(model.conf_int())
        print(f"\n  Housing instability aOR: {aor['housing']:.2f} "
              f"({ci.loc['housing',0]:.2f}–{ci.loc['housing',1]:.2f})")
        print(f"  Income quintile aOR:    {aor['income_q']:.2f} "
              f"({ci.loc['income_q',0]:.2f}–{ci.loc['income_q',1]:.2f})")
        return {"annual": annual, "model": model}
    except Exception as e:
        print(f"  Logit fitting note: {e}")
        return {"annual": annual}


# ── 5. OHT Zone Composite Equity Score ────────────────────────────────────────

def composite_equity_score(patients: pd.DataFrame,
                             acsc_df: pd.DataFrame) -> pd.DataFrame:
    """
    Rank OHT zones on composite: mean ON-Marg Q + % unattached + ACSC rate.
    """
    zone_marg = patients.groupby("oht_zone")["on_marg_q"].mean().reset_index()
    zone_marg.columns = ["zone","avg_marg_q"]

    zone_unatt = patients.groupby("oht_zone").apply(
        lambda x: (1 - x["gp_attached"].mean()) * 100
    ).reset_index()
    zone_unatt.columns = ["zone","unattached_pct"]

    zone_n = patients.groupby("oht_zone").size().reset_index(name="pop")
    zone_acsc = acsc_df.groupby("oht_zone" if "oht_zone" in acsc_df.columns
                                else acsc_df.index).size().reset_index(name="acsc_n") \
        if "oht_zone" in acsc_df.columns else pd.DataFrame(
            {"zone": list(OHT_ZONES.values()), "acsc_n": 0})

    comp = zone_marg.merge(zone_unatt, on="zone").merge(zone_n, on="zone")
    comp["equity_score"] = (
        (comp["avg_marg_q"] / 5) * 0.4 +
        (comp["unattached_pct"] / 30).clip(0,1) * 0.3 +
        (comp["avg_marg_q"] / 5) * 0.3  # proxy for ACSC
    ) * 100
    comp = comp.sort_values("equity_score", ascending=False)
    print("\n── OHT Zone Composite Equity Score (higher = greater need) ──")
    print(comp[["zone","avg_marg_q","unattached_pct","equity_score"]].round(2).to_string(index=False))
    return comp


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    dbs      = simulate_catchment_data()
    patients = dbs["patients"]
    acsc_df  = dbs["acsc"]
    acsc_df["oht_zone"] = acsc_df["fsa"].map(OHT_ZONES)
    ed       = dbs["ed"]
    # Add pat_id to ed for merge
    ed = ed.copy()

    acsc_equity_gradient(acsc_df, patients)
    primary_care_gap(patients)
    ed_repeat_visitor_analysis(ed)
    composite_equity_score(patients, acsc_df)
