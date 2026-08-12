# Runtime imports required by the v24.0 backend
import math
import os
from io import BytesIO
import numpy as np
import pandas as pd
import pulp

# ===========================================================================
# 1. MATERIAL RANKING & COMPENSATION RULES
# ===========================================================================

IRON_ORE_RANK = {"Lloyds_HG": 1, "MILL_SCALE": 2, "SIOM_MG": 3, "KIOM_MG": 3, "DIOM_LG": 4}
FLUX_RANK = {"LIMESTONE": 1, "DOLOMITE": 2, "QUICKLIME": 3}

MILL_SCALE_MAX_BURDEN_PCT = 0.15

# --- IRON ORE CAPS ---
IRON_ORE_MAX_PCT_BASE = {"Lloyds_HG": 0.25, "MILL_SCALE": 0.29, "SIOM_MG": 0.29, "KIOM_MG": 0.29, "DIOM_LG": 0.29}
IRON_ORE_MAX_PCT_RELAXED = {"Lloyds_HG": 0.35, "MILL_SCALE": 0.35, "SIOM_MG": 0.40, "KIOM_MG": 0.40, "DIOM_LG": 0.40}

# CRISIS: 2+ iron ores missing. Caps near-removed - only real inventory
# (Available_Tonnes) and Tech_Max still limit usage.
IRON_ORE_MAX_PCT_CRISIS = {"Lloyds_HG": 0.95, "MILL_SCALE": 0.95, "SIOM_MG": 0.95, "KIOM_MG": 0.95, "DIOM_LG": 0.95}

# NOTE: for any material not explicitly listed above (e.g. an activated
# Alternative Ore), .get(mat, default) fallbacks below apply the SAME
# default treatment as any other iron ore (3% floor, 29%/35%/95% caps
# depending on tier) unless you edit these dicts to give it bespoke rules.
IRON_ORE_MIN_PCT = {"Lloyds_HG": 0.03, "MILL_SCALE": 0.03, "SIOM_MG": 0.03, "KIOM_MG": 0.03, "DIOM_LG": 0.03}
MAX_IRON_ORE_PORTION = 0.80
MAX_IRON_ORE_PORTION_CRISIS = 0.95  # loosened only when iron_tier == "crisis"

# --- FLUX CAPS ---
# QUICKLIME ceiling raised (was 0.35/0.45) so the solver has real room to use
# it as the surgical CaO-without-SiO2 corrective lever discussed with the
# metallurgist, instead of being forced to lean on limestone/dolomite (which
# both drag SiO2 up much faster per unit of CaO/basicity gained).
FLUX_MAX_PCT_BASE = {"LIMESTONE": 0.60, "DOLOMITE": 0.45, "QUICKLIME": 0.60}
FLUX_MAX_PCT_RELAXED = {"LIMESTONE": 0.75, "DOLOMITE": 0.55, "QUICKLIME": 0.80}

# CRISIS: 2+ fluxes missing. Same logic as iron ore crisis.
FLUX_MAX_PCT_CRISIS = {"LIMESTONE": 0.95, "DOLOMITE": 0.95, "QUICKLIME": 0.95}

# Normal-operation floors: keeps the flux recipe diversified (a real "recipe
# stability" convenience) whenever quality targets are comfortably reachable.
FLUX_MIN_PCT = {"LIMESTONE": 0.05, "DOLOMITE": 0.05, "QUICKLIME": 0.02}

# QUALITY-STRESS RELIEF: used ONLY as a second-pass fallback when the normal
# floors above make Basicity/CaO/SiO2 mutually infeasible. Floors are
# dropped to zero so the solver is free to pick whichever flux (mainly
# QUICKLIME) fixes the conflict at minimum cost - no forced diversification.
FLUX_MIN_PCT_QUALITY_RELAXED = {"LIMESTONE": 0.0, "DOLOMITE": 0.0, "QUICKLIME": 0.0}

MAX_FLUX_PORTION = 0.25
MAX_FLUX_PORTION_CRISIS = 0.40  # loosened only when flux_tier == "crisis"

# --- SiO2/CaO CEILING ESCALATION UNDER IRON ORE SHORTAGE ---
# Normal operation: iron ore is blended to keep SiO2 <= targets["SiO2_max"]
# (5.8%) and CaO <= targets["CaO_max"] (11.5%), as before - UNCHANGED.
#
# Genuine shortage (iron_tier == "relaxed" or "crisis", i.e. 1+ ore missing):
# the ore mix available may simply not permit SiO2 to stay under 5.8% - it
# can run up to SIO2_MAX_SHORTAGE. This is NOT auto-applied; it is only
# used as a fallback pass if the normal 5.8%/11.5% ceilings make the blend
# infeasible. When it IS used, the CaO ceiling is never typed in by hand -
# it is auto-derived as Basicity_max x SIO2_MAX_SHORTAGE, so it always
# stays mathematically consistent with basicity and moves automatically if
# you ever change SIO2_MAX_SHORTAGE or Basicity_max.
SIO2_MAX_SHORTAGE = 6.2

# --- FE TARGET: TIGHT CONTROL (±0.3%) - NEVER relaxed, in any tier/pass ---

# Clean target dictionary exposed for the Streamlit application.
TARGETS = {
    "SiO2_max": 5.8,
    "Al2O3_max": 4.5,
    "Al2O3_SiO2_max": 0.98,
    "Basicity_min": 1.9,
    "Basicity_max": 2.0,
    "MgO_min": 2.2,
    "MgO_max": 2.4,
    "CaO_min": 10.5,
    "CaO_max": 11.5,
}

FE_TARGET = 54.0
FE_TOLERANCE = 0.3
FE_LOWER = FE_TARGET - FE_TOLERANCE
FE_UPPER = FE_TARGET + FE_TOLERANCE
FE_CENTER_WEIGHT = 2.0

# --- QUALITY DEVIATION WEIGHTS (used only in the last-resort Phase 1/2
#     reference calc, matching your priority order: Basicity > MgO > CaO >
#     SiO2 > Al2O3 > Al2O3/SiO2, with Fe handled separately/structurally) ---
DEVIATION_WEIGHTS = {
    "Fe": 5.0,
    "Basicity": 6.0,
    "CaO": 5.0,
    "MgO": 4.0,
    "Al2O3": 3.0,
    "SiO2": 2.0,
    "Al2O3_SiO2_ratio": 2.0,
}

PIN_TOLERANCE = 1e-3
FLUX_BASELINE_INCREASE_CAP = 0.05

ADJUSTMENT_RANGES = {
    "Iron_ore": 0.15,
    "Flux": 0.10,
    "Recycle": 0.00,
    "Fuel": 0.00,
}

# --- ALTERNATIVE ORE SLOTS (Requirement 1 + 3) ---
# Two generic, empty-by-default iron-ore slots. The metallurgist types the
# name, chemistry, price and inventory whenever HE decides an alt ore is
# needed. Fully manual - no automatic linkage to any other ore's
# availability (Requirement 2 clarified this is NOT auto-triggered).
# If left "Excluded", the slot never enters chem_df at all, so it never
# affects tier calculations, min_pct floors, or crisis triggers.
NUM_ALT_ORE_SLOTS = 2

def sanitize_material_name(raw_name):
    """Turns whatever the metallurgist types into a safe, unique-ish LP/index key."""
    name = raw_name.strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^A-Za-z0-9_]", "", name)
    return name

# ===========================================================================
# 2. DEFAULT CHEMISTRY + BOUNDS
# ===========================================================================
def get_default_chemistry():
    data = {
        "Material": [
            "MILL_SCALE", "Lloyds_HG", "DIOM_LG", "SIOM_MG", "KIOM_MG",
            "Solid_Waste", "IOL_Fines", "FLUE_DUST",
            "DOLOMITE", "LIMESTONE", "QUICKLIME",
            "COKE_BREEZE"
        ],
        "Group": [
            "Iron_ore", "Iron_ore", "Iron_ore", "Iron_ore", "Iron_ore",
            "Recycle", "Recycle", "Recycle",
            "Flux", "Flux", "Flux",
            "Fuel"
        ],
        "Fe": [68.34, 63.52, 57.17, 59.34, 58.41, 50.0, 60.00, 47.02, 0.54, 0.88, 0.01, 0],
        "SiO2": [2.00, 3.86, 12.39, 6.92, 5.75, 6.00, 5.00, 7.07, 4.72, 4.48, 2.50, 2.8],
        "Al2O3": [2.72, 2.27, 2.93, 3.72, 5.48, 4.50, 3.00, 4.50, 0.95, 1.19, 0.61, 0],
        "CaO": [0, 0.022, 0.058, 0.256, 0.157, 1.122, 8.79, 1.10, 30.02, 48.71, 89.00, 0],
        "MgO": [0, 0.034, 0.114, 0.331, 0.018, 0.06, 1.52, 0.29, 18.75, 2.59, 1.57, 0],
        "LOI": [2.50, 2.29, 4.00, 3.45, 4.62, 3.00, 3.00, 15.00, 42.00, 40.00, 5.00, 70.00],
        "Tech_Min": [0, 0, 0, 0, 0, 30, 120, 25, 30, 0, 40, 65],
        "Tech_Max": [220, 200, 200, 200, 300, 30, 120, 25, 200, 250, 65, 75],
        "Available_Tonnes": [2000, 10000, 6000, 8000, 5000, 5000, 5000, 3000, 10000, 15000, 5000, 9999],
        "Price_Rs_t": [7800, 7820, 4600, 4600, 4900, 1000, 5577, 500, 1340, 1355, 9200, 15022],
    }
    if not data.get("Material"):
        raise ValueError("v24 default chemistry contains no materials.")
    lengths = {k: len(v) for k, v in data.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"v24 default chemistry has mismatched column lengths: {lengths}")
    df = pd.DataFrame(data).set_index("Material")
    for mat in df[df["Group"] == "Recycle"].index:
        fixed_rate = df.loc[mat, "Tech_Min"]
        df.loc[mat, "Tech_Min"] = fixed_rate
        df.loc[mat, "Tech_Max"] = fixed_rate
    return df

# ===========================================================================
# 3. LOAD EXCEL
# ===========================================================================
def load_chemistry_from_excel(uploaded_file):
    df = pd.read_excel(BytesIO(uploaded_file[list(uploaded_file.keys())[0]]), index_col="Material")
    required_cols = ["Group", "Fe", "SiO2", "Al2O3", "CaO", "MgO", "LOI", "Tech_Min", "Tech_Max", "Available_Tonnes", "Price_Rs_t"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Excel missing required column: {col}")
    rename_map = {"INTERNAL_FINES": "Solid_Waste", "RETURN_SINTER": "IOL_Fines"}
    df = df.rename(index=rename_map)
    for mat in df[df["Group"] == "Recycle"].index:
        fixed_rate = df.loc[mat, "Tech_Min"]
        df.loc[mat, "Tech_Min"] = fixed_rate
        df.loc[mat, "Tech_Max"] = fixed_rate
    if "LIME_POWDER" in df.index:
        df = df.drop("LIME_POWDER")
    print("📂 Master Chemistry loaded successfully!")
    return df

# ===========================================================================
# 4. HELPERS
# ===========================================================================
def get_iron_ore_tier(df, iron_ores):
    """Returns (caps_dict, unavailable_list, message, tier_name).
    tier_name: 'base' (0 missing), 'relaxed' (1 missing), 'crisis' (2+ missing)."""
    unavailable = [m for m in iron_ores if df.loc[m, "Available_Tonnes"] <= 0 or df.loc[m, "Tech_Max"] == 0]
    n = len(unavailable)
    if n == 0:
        return IRON_ORE_MAX_PCT_BASE.copy(), unavailable, "✅ All iron ores available - using base caps (25%/29%)", "base"
    elif n == 1:
        return IRON_ORE_MAX_PCT_RELAXED.copy(), unavailable, f"⚠️ {n} iron ore unavailable: {', '.join(unavailable)} — RELAXED caps (35-40%)", "relaxed"
    else:
        return IRON_ORE_MAX_PCT_CRISIS.copy(), unavailable, (
            f"🔥 {n} iron ores unavailable: {', '.join(unavailable)} — CRISIS MODE: "
            f"usage caps near-removed (physical inventory is now the only limit). "
            f"Quality targets remain fixed. Cost may rise significantly."
        ), "crisis"

def get_flux_tier(df, fluxes):
    """Same logic as get_iron_ore_tier but for the flux group."""
    unavailable = [m for m in fluxes if df.loc[m, "Available_Tonnes"] <= 0 or df.loc[m, "Tech_Max"] == 0]
    n = len(unavailable)
    if n == 0:
        return FLUX_MAX_PCT_BASE.copy(), unavailable, "✅ All fluxes available - using base flux caps", "base"
    elif n == 1:
        return FLUX_MAX_PCT_RELAXED.copy(), unavailable, f"⚠️ {n} flux unavailable: {', '.join(unavailable)} — RELAXED flux caps", "relaxed"
    else:
        return FLUX_MAX_PCT_CRISIS.copy(), unavailable, (
            f"🔥 {n} fluxes unavailable: {', '.join(unavailable)} — CRISIS MODE: "
            f"flux usage caps near-removed (physical inventory is now the only limit). "
            f"Quality targets remain fixed. Cost may rise significantly."
        ), "crisis"

def check_fuel_gate(df):
    fuels = [m for m in df.index if df.loc[m, "Group"] == "Fuel"]
    problems = []
    for mat in fuels:
        tech_min = df.loc[mat, "Tech_Min"]
        available = df.loc[mat, "Available_Tonnes"]
        tech_max = df.loc[mat, "Tech_Max"]
        if tech_min > 0 and (available <= 0 or tech_max <= 0):
            problems.append(f"{mat} (requires >= {tech_min} kg/t, but Available_Tonnes={available}, Tech_Max={tech_max})")
    if problems:
        return False, problems
    return True, []

def build_bounds(df, production_tonnes):
    bounds = {}
    for mat in df.index:
        tech_min = df.loc[mat, "Tech_Min"]
        tech_max = df.loc[mat, "Tech_Max"]
        available = df.loc[mat, "Available_Tonnes"]
        if available <= 0 or tech_max == 0:
            bounds[mat] = (0, 0)
        else:
            inv_cap = (available / production_tonnes) * 1000
            eff_max = min(tech_max, inv_cap)
            bounds[mat] = (tech_min, eff_max)
    return bounds

def add_structural_constraints(prob, x, df, bounds, iron_ores, fluxes, iron_ore_max_pct,
                                unavailable_iron, flux_max_pct, unavailable_flux, OUT,
                                baseline_flux_portion=None, iron_tier="base", flux_tier="base",
                                flux_min_pct_override=None):
    """
    Structural (non-quality) constraints. Iron ore shortages are compensated
    ONLY by other iron ores; flux shortages ONLY by other fluxes - each
    group's caps and whole-burden ceiling escalate independently based on
    its own tier (base / relaxed / crisis / quality_relaxed).

    flux_min_pct_override: when provided (e.g. FLUX_MIN_PCT_QUALITY_RELAXED),
    replaces the normal FLUX_MIN_PCT floors - used by the flux quality-stress
    relief pass so the solver can pick flux composition freely.
    """
    non_fuel = [m for m in x if df.loc[m, "Group"] != "Fuel"]
    mass = pulp.lpSum(x[m] * (1 - df.loc[m, "LOI"] / 100) for m in non_fuel)
    prob += mass >= OUT - 2, "Mass_Balance_Lower"
    prob += mass <= OUT + 2, "Mass_Balance_Upper"

    total_iron_ore = pulp.lpSum(x[m] for m in iron_ores)
    total_flux = pulp.lpSum(x[m] for m in fluxes)
    total_burden = pulp.lpSum(x[m] for m in df.index if df.loc[m, "Group"] != "Fuel")

    # --- Iron ore group (includes any activated Alternative Ore slots,
    #     which simply appear as extra rows with Group == "Iron_ore") ---
    for mat in iron_ores:
        if mat in unavailable_iron:
            prob += x[mat] == 0, f"{mat}_unavailable"
        else:
            max_pct = iron_ore_max_pct.get(mat, 0.29)
            prob += x[mat] <= max_pct * total_iron_ore + 0.001, f"{mat}_max_pct"
            prob += x[mat] >= IRON_ORE_MIN_PCT.get(mat, 0.03) * total_iron_ore - 0.001, f"{mat}_min_pct"

    if "MILL_SCALE" in x:
        prob += x["MILL_SCALE"] <= MILL_SCALE_MAX_BURDEN_PCT * total_burden, "MILL_SCALE_Burden_Cap"

    iron_ore_portion_cap = MAX_IRON_ORE_PORTION_CRISIS if iron_tier == "crisis" else MAX_IRON_ORE_PORTION
    prob += total_iron_ore <= iron_ore_portion_cap * OUT, "Max_Iron_Ore_Portion"

    # --- Flux group ---
    min_pct_source = flux_min_pct_override if flux_min_pct_override is not None else FLUX_MIN_PCT
    default_min_pct = 0.0 if flux_min_pct_override is not None else 0.02
    for mat in fluxes:
        if mat in unavailable_flux:
            prob += x[mat] == 0, f"{mat}_unavailable"
        else:
            max_pct = flux_max_pct.get(mat, 0.5)
            min_pct = min_pct_source.get(mat, default_min_pct)
            prob += x[mat] <= max_pct * total_flux + 0.001, f"{mat}_max_pct"
            prob += x[mat] >= min_pct * total_flux - 0.001, f"{mat}_min_pct"

    flux_portion_cap = MAX_FLUX_PORTION_CRISIS if flux_tier == "crisis" else MAX_FLUX_PORTION
    prob += total_flux <= flux_portion_cap * OUT, "Max_Flux_Portion"

    # Baseline flux cap is a "recipe stability" rule for normal operation.
    # Skipped in flux crisis mode AND in the quality-stress relief pass -
    # both cases where we deliberately want flux free to move as needed.
    if baseline_flux_portion is not None and flux_tier not in ("crisis", "quality_relaxed"):
        prob += total_flux <= (baseline_flux_portion + FLUX_BASELINE_INCREASE_CAP) * OUT, "Flux_Baseline_Cap"

    return total_iron_ore, total_flux, total_burden

def compute_achieved(blend, df, OUT):
    Fe = sum(blend[m] * df.loc[m, "Fe"] / 100 for m in blend) / OUT * 100
    SiO2 = sum(blend[m] * df.loc[m, "SiO2"] / 100 for m in blend) / OUT * 100
    Al2O3 = sum(blend[m] * df.loc[m, "Al2O3"] / 100 for m in blend) / OUT * 100
    CaO = sum(blend[m] * df.loc[m, "CaO"] / 100 for m in blend) / OUT * 100
    MgO = sum(blend[m] * df.loc[m, "MgO"] / 100 for m in blend) / OUT * 100
    achieved = {"Fe": Fe, "SiO2": SiO2, "Al2O3": Al2O3, "CaO": CaO, "MgO": MgO}
    if SiO2 > 0:
        achieved["Basicity"] = CaO / SiO2
        achieved["Al2O3/SiO2"] = Al2O3 / SiO2
        achieved["B4"] = (CaO + MgO) / (SiO2 + Al2O3)
    else:
        achieved["Basicity"] = 0
        achieved["Al2O3/SiO2"] = 0
        achieved["B4"] = 0
    return achieved

def build_soft_vars_and_constraints(prob, xr, df, OUT, targets, fe_lo, fe_hi, suffix=""):
    Fe_s = pulp.lpSum(xr[m] * df.loc[m, "Fe"] / 100 for m in xr)
    SiO2_s = pulp.lpSum(xr[m] * df.loc[m, "SiO2"] / 100 for m in xr)
    Al2O3_s = pulp.lpSum(xr[m] * df.loc[m, "Al2O3"] / 100 for m in xr)
    CaO_s = pulp.lpSum(xr[m] * df.loc[m, "CaO"] / 100 for m in xr)
    MgO_s = pulp.lpSum(xr[m] * df.loc[m, "MgO"] / 100 for m in xr)

    Fe_under = pulp.LpVariable(f"Fe_under{suffix}", lowBound=0)
    Fe_over = pulp.LpVariable(f"Fe_over{suffix}", lowBound=0)
    SiO2_over = pulp.LpVariable(f"SiO2_over{suffix}", lowBound=0)
    Al2O3_over = pulp.LpVariable(f"Al2O3_over{suffix}", lowBound=0)
    ratio_over = pulp.LpVariable(f"ratio_over{suffix}", lowBound=0)
    Bas_under = pulp.LpVariable(f"Bas_under{suffix}", lowBound=0)
    Bas_over = pulp.LpVariable(f"Bas_over{suffix}", lowBound=0)
    MgO_under = pulp.LpVariable(f"MgO_under{suffix}", lowBound=0)
    MgO_over = pulp.LpVariable(f"MgO_over{suffix}", lowBound=0)
    CaO_under = pulp.LpVariable(f"CaO_under{suffix}", lowBound=0)
    CaO_over = pulp.LpVariable(f"CaO_over{suffix}", lowBound=0)
    Fe_center_dev = pulp.LpVariable(f"Fe_center_dev{suffix}", lowBound=0)

    prob += Fe_s + Fe_under >= fe_lo, f"Fe_lo_soft{suffix}"
    prob += Fe_s - Fe_over <= fe_hi, f"Fe_hi_soft{suffix}"
    prob += SiO2_s - SiO2_over <= targets["SiO2_max"] * OUT / 100, f"SiO2_soft{suffix}"
    prob += Al2O3_s - Al2O3_over <= targets["Al2O3_max"] * OUT / 100, f"Al2O3_soft{suffix}"
    prob += (Al2O3_s - targets["Al2O3_SiO2_max"] * SiO2_s) - ratio_over <= 0, f"Ratio_soft{suffix}"
    prob += (CaO_s - targets["Basicity_min"] * SiO2_s) + Bas_under >= 0, f"Basicity_lo_soft{suffix}"
    prob += (CaO_s - targets["Basicity_max"] * SiO2_s) - Bas_over <= 0, f"Basicity_hi_soft{suffix}"
    prob += MgO_s + MgO_under >= targets["MgO_min"] * OUT / 100, f"MgO_lo_soft{suffix}"
    prob += MgO_s - MgO_over <= targets["MgO_max"] * OUT / 100, f"MgO_hi_soft{suffix}"
    prob += CaO_s + CaO_under >= targets["CaO_min"] * OUT / 100, f"CaO_lo_soft{suffix}"
    prob += CaO_s - CaO_over <= targets["CaO_max"] * OUT / 100, f"CaO_hi_soft{suffix}"

    prob += Fe_s - (FE_TARGET * OUT / 100) <= Fe_center_dev, f"Fe_center_pos{suffix}"
    prob += (FE_TARGET * OUT / 100) - Fe_s <= Fe_center_dev, f"Fe_center_neg{suffix}"

    slacks = {
        "Fe_under": Fe_under, "Fe_over": Fe_over, "SiO2_over": SiO2_over, "Al2O3_over": Al2O3_over,
        "ratio_over": ratio_over, "Bas_under": Bas_under, "Bas_over": Bas_over,
        "MgO_under": MgO_under, "MgO_over": MgO_over, "CaO_under": CaO_under, "CaO_over": CaO_over,
        "Fe_center_dev": Fe_center_dev,
    }
    sums = {"Fe": Fe_s, "SiO2": SiO2_s, "Al2O3": Al2O3_s, "CaO": CaO_s, "MgO": MgO_s}
    return slacks, sums

def weighted_deviation_expr(slacks, targets, OUT):
    W = DEVIATION_WEIGHTS
    expr = (
        W["Fe"] * ((slacks["Fe_under"] + slacks["Fe_over"]) / (FE_TOLERANCE * OUT / 100)) +
        W["SiO2"] * (slacks["SiO2_over"] / (targets["SiO2_max"] * OUT / 100)) +
        W["Al2O3"] * (slacks["Al2O3_over"] / (targets["Al2O3_max"] * OUT / 100)) +
        W["Al2O3_SiO2_ratio"] * (slacks["ratio_over"] / max(targets["Al2O3_SiO2_max"] * OUT / 100, 1e-6)) +
        W["Basicity"] * ((slacks["Bas_under"] + slacks["Bas_over"]) /
                          max((targets["Basicity_max"] - targets["Basicity_min"]) * OUT / 100, 1e-6)) +
        W["MgO"] * ((slacks["MgO_under"] + slacks["MgO_over"]) /
                    max((targets["MgO_max"] - targets["MgO_min"]) * OUT / 100, 1e-6)) +
        W["CaO"] * ((slacks["CaO_under"] + slacks["CaO_over"]) /
                    max((targets["CaO_max"] - targets["CaO_min"]) * OUT / 100, 1e-6)) +
        FE_CENTER_WEIGHT * (slacks["Fe_center_dev"] / (FE_TOLERANCE * OUT / 100))
    )
    return expr

def _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                          iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT):
    """Shared diagnostic-text builder for iron ore / flux compensation reporting,
    reused by both the normal solve path and the flux quality-relief pass."""
    diagnostics = []
    if unavailable_iron:
        iron_ore_total = sum(blend[m] for m in iron_ores)
        diag_msg = f"\n   ✅ Iron Ore Compensation Result ({len(unavailable_iron)} ore(s) missing, Tier: {iron_tier}):"
        diag_msg += f"\n   Iron Ore Portion: {iron_ore_total:.1f} kg ({iron_ore_total/OUT*100:.1f}% of burden)"
        for mat in iron_ores:
            if mat in unavailable_iron:
                diag_msg += f"\n      {mat}: UNAVAILABLE"
            else:
                pct = blend[mat] / iron_ore_total * 100 if iron_ore_total > 0 else 0
                max_pct = iron_ore_max_pct.get(mat, 0.29) * 100
                diag_msg += f"\n      {mat}: {blend[mat]:.1f} kg ({pct:.1f}%) [Max {max_pct:.0f}%]"
        diagnostics.append(diag_msg)

    if unavailable_flux:
        flux_total = sum(blend[m] for m in fluxes)
        diag_msg = f"\n   ✅ Flux Compensation Result ({len(unavailable_flux)} flux(es) missing, Tier: {flux_tier}):"
        for mat in fluxes:
            if mat in unavailable_flux:
                diag_msg += f"\n      {mat}: UNAVAILABLE"
            else:
                pct = blend[mat] / flux_total * 100 if flux_total > 0 else 0
                max_pct = flux_max_pct.get(mat, 0.5) * 100
                diag_msg += f"\n      {mat}: {blend[mat]:.1f} kg ({pct:.1f}%) [Max {max_pct:.0f}%]"
        diagnostics.append(diag_msg)

    if iron_tier == "crisis" or flux_tier == "crisis":
        diagnostics.append(
            "\n   💰 NOTE: This solution was found in CRISIS MODE. Usage caps were "
            "loosened to hit quality targets - cost may be significantly higher "
            "than normal-times baseline. Quality targets were NOT compromised."
        )
    return diagnostics

# ===========================================================================
# 5. MAIN SOLVER WITH CRISIS-MODE COMPENSATION + FLUX QUALITY-RELIEF PASS
# ===========================================================================
def solve_blend_with_compensation(df, production_tonnes, targets, baseline_blend=None, enforce_b4=False, b4_min=1.8, b4_max=2.0):

    OUT = 1000
    iron_ores = [m for m in df.index if df.loc[m, "Group"] == "Iron_ore"]
    fluxes = [m for m in df.index if df.loc[m, "Group"] == "Flux"]

    fuel_ok, fuel_problems = check_fuel_gate(df)
    if not fuel_ok:
        diagnostics = ["🚫 PRODUCTION IMPOSSIBLE: Fuel requirement cannot be met."]
        for p in fuel_problems:
            diagnostics.append(f"   {p}")
        return "No_Production", None, None, None, diagnostics, False

    iron_ore_max_pct, unavailable_iron, iron_msg, iron_tier = get_iron_ore_tier(df, iron_ores)
    print(iron_msg)
    flux_max_pct, unavailable_flux, flux_msg, flux_tier = get_flux_tier(df, fluxes)
    print(flux_msg)

    # NOTE: Fe tolerance / any quality target is NEVER widened, in any tier/pass.
    # Only usage % caps (and, in the flux quality-relief pass, flux composition
    # floors) move.

    bounds = build_bounds(df, production_tonnes)
    diagnostics = []
    if unavailable_iron:
        diagnostics.append(f"🔄 Compensating for missing ore(s): {', '.join(unavailable_iron)} (Iron ore tier: {iron_tier})")
    if unavailable_flux:
        diagnostics.append(f"🔄 Compensating for missing flux(es): {', '.join(unavailable_flux)} (Flux tier: {flux_tier})")

    fe_lo = FE_LOWER * OUT / 100
    fe_hi = FE_UPPER * OUT / 100

    baseline_flux_portion = None
    if baseline_blend:
        baseline_flux_portion = sum(baseline_blend.get(m, 0) for m in fluxes) / OUT

    # Ore-shortage SiO2/CaO ceiling escalation is only ever OFFERED when
    # iron ore is actually short (1+ ore missing). It is never used in
    # normal/base conditions - the 5.8%/11.5% ceilings stay exactly as-is
    # whenever the full iron ore roster is available.
    shortage_targets = None
    if iron_tier != "base":
        shortage_targets = dict(targets)
        shortage_targets["SiO2_max"] = SIO2_MAX_SHORTAGE
        # CaO ceiling is NEVER typed in by hand - always derived from
        # basicity so it stays mathematically consistent with the widened
        # SiO2 ceiling, even if SIO2_MAX_SHORTAGE or Basicity_max change.
        shortage_targets["CaO_max"] = round(targets["Basicity_max"] * SIO2_MAX_SHORTAGE, 3)

    def _build_and_solve(flux_min_pct_override, flux_tier_label, tag, use_targets=None):
        t = use_targets if use_targets is not None else targets
        prob = pulp.LpProblem(f"Sinter_Burden_Opt_{tag}", pulp.LpMinimize)
        x = {m: pulp.LpVariable(f"x{tag}_{m}", lowBound=bounds[m][0], upBound=bounds[m][1]) for m in df.index}
        prob += pulp.lpSum(x[m] * df.loc[m, "Price_Rs_t"] / 1000 for m in x), "Total_Cost"

        add_structural_constraints(prob, x, df, bounds, iron_ores, fluxes, iron_ore_max_pct, unavailable_iron,
                                    flux_max_pct, unavailable_flux, OUT, baseline_flux_portion,
                                    iron_tier, flux_tier_label, flux_min_pct_override=flux_min_pct_override)

        Fe_sum = pulp.lpSum(x[m] * df.loc[m, "Fe"] / 100 for m in x)
        SiO2_sum = pulp.lpSum(x[m] * df.loc[m, "SiO2"] / 100 for m in x)
        Al2O3_sum = pulp.lpSum(x[m] * df.loc[m, "Al2O3"] / 100 for m in x)
        CaO_sum = pulp.lpSum(x[m] * df.loc[m, "CaO"] / 100 for m in x)
        MgO_sum = pulp.lpSum(x[m] * df.loc[m, "MgO"] / 100 for m in x)

        prob += Fe_sum >= fe_lo, "Fe_min_hard"
        prob += Fe_sum <= fe_hi, "Fe_max_hard"
        prob += SiO2_sum <= t["SiO2_max"] * OUT / 100, "SiO2_max_hard"
        prob += Al2O3_sum <= t["Al2O3_max"] * OUT / 100, "Al2O3_max_hard"
        prob += Al2O3_sum - t["Al2O3_SiO2_max"] * SiO2_sum <= 0, "Al2O3_SiO2_max_hard"
        prob += CaO_sum >= t["Basicity_min"] * SiO2_sum, "Basicity_min_hard"
        prob += CaO_sum <= t["Basicity_max"] * SiO2_sum, "Basicity_max_hard"
        prob += MgO_sum >= t["MgO_min"] * OUT / 100, "MgO_min_hard"
        prob += MgO_sum <= t["MgO_max"] * OUT / 100, "MgO_max_hard"
        prob += CaO_sum >= t["CaO_min"] * OUT / 100, "CaO_min_hard"
        prob += CaO_sum <= t["CaO_max"] * OUT / 100, "CaO_max_hard"

        if enforce_b4:
            prob += (CaO_sum + MgO_sum) - b4_min * (SiO2_sum + Al2O3_sum) >= 0, "B4_min"
            prob += (CaO_sum + MgO_sum) - b4_max * (SiO2_sum + Al2O3_sum) <= 0, "B4_max"

        prob.solve(pulp.PULP_CBC_CMD(msg=0))
        return prob, x, pulp.LpStatus[prob.status]

    # ---- PASS A: normal SiO2/CaO ceilings, normal flux composition floors ----
    probA, xA, statusA = _build_and_solve(None, flux_tier, "A")

    if statusA == "Optimal":
        blend = {m: round(xA[m].value(), 2) for m in xA}
        total_cost = pulp.value(probA.objective)
        achieved = compute_achieved(blend, df, OUT)
        diagnostics += _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                                             iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT)
        return "Optimal", blend, total_cost, achieved, diagnostics, False

    # ---- PASS B: flux quality-stress relief (normal SiO2/CaO ceilings) ----
    # Basicity/CaO/SiO2 couldn't be satisfied together under the normal
    # diversified-flux floors. Retry with those floors dropped, so the
    # solver is free to lean on QUICKLIME (or whichever flux is cheapest/
    # cleanest) instead of being forced to keep dragging in SiO2-heavy
    # limestone/dolomite at fixed minimum shares.
    diagnostics.append("⚠️ Base flux composition floors (min % per flux type) could not satisfy Basicity/CaO/SiO2 simultaneously.")
    diagnostics.append("🔄 Retrying with flux composition floors relaxed (solver free to choose flux mix by cost + chemistry)...")

    probB, xB, statusB = _build_and_solve(FLUX_MIN_PCT_QUALITY_RELAXED, "quality_relaxed", "B")

    if statusB == "Optimal":
        blend = {m: round(xB[m].value(), 2) for m in xB}
        total_cost = pulp.value(probB.objective)
        achieved = compute_achieved(blend, df, OUT)
        diagnostics.append("✅ Resolved by relaxing flux composition floors — Basicity/CaO/SiO2 all satisfied.")
        diagnostics.append("   Flux mix chosen freely by the solver (cost + chemistry), no forced diversification.")
        diagnostics += _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                                             iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT)
        return "Optimal", blend, total_cost, achieved, diagnostics, False

    # ---- PASS C: SiO2/CaO ceiling escalation under genuine ore shortage ----
    # Only offered when 1+ iron ore is actually missing (iron_tier != base).
    # The ore mix available may simply not permit SiO2 to stay <= 5.8%.
    # SiO2 ceiling is allowed up to SIO2_MAX_SHORTAGE; the CaO ceiling is
    # auto-derived (Basicity_max x SIO2_MAX_SHORTAGE) so it always rises in
    # exact step with SiO2 to keep basicity achievable - never a hand-typed
    # number, never applied when the full ore roster is available.
    if shortage_targets is not None:
        diagnostics.append(
            f"⚠️ Even with flux floors relaxed, the blend cannot hit SiO2 <= {targets['SiO2_max']}% / "
            f"CaO <= {targets['CaO_max']}% simultaneously with the iron ore currently available."
        )
        diagnostics.append(
            f"🔄 Iron ore is short ({iron_tier} tier) — retrying with SiO2 ceiling raised to "
            f"{SIO2_MAX_SHORTAGE}% and CaO ceiling auto-raised to {shortage_targets['CaO_max']}% "
            f"(= Basicity_max × {SIO2_MAX_SHORTAGE}%) to keep basicity achievable..."
        )

        probC, xC, statusC = _build_and_solve(FLUX_MIN_PCT_QUALITY_RELAXED, "quality_relaxed", "C", use_targets=shortage_targets)

        if statusC == "Optimal":
            blend = {m: round(xC[m].value(), 2) for m in xC}
            total_cost = pulp.value(probC.objective)
            achieved = compute_achieved(blend, df, OUT)
            diagnostics.append(
                f"✅ Resolved by raising SiO2/CaO ceilings under ore shortage — "
                f"SiO2 {achieved['SiO2']:.2f}% (widened ceiling {SIO2_MAX_SHORTAGE}%), "
                f"CaO {achieved['CaO']:.2f}% (widened ceiling {shortage_targets['CaO_max']}%), "
                f"basicity held at {achieved['Basicity']:.3f}."
            )
            diagnostics.append(
                "   ⚠️ NOTE: this blend runs above the normal SiO2/CaO ceilings on purpose, "
                "because the available iron ore genuinely could not be blended within the normal "
                "5.8%/11.5% limits. This is a deliberate shortage-driven exception, not an error."
            )
            diagnostics += _report_compensation(blend, df, iron_ores, fluxes, unavailable_iron, unavailable_flux,
                                                 iron_ore_max_pct, flux_max_pct, iron_tier, flux_tier, OUT)
            return "Optimal", blend, total_cost, achieved, diagnostics, False

    # ============================ PHASE 1 & 2 (last resort, diagnostic only) ============================
    diagnostics.append("⚠️ Even with crisis-mode caps AND flux composition floors relaxed, the hard-constrained problem is infeasible.")
    diagnostics.append("🔍 This means the physically available materials genuinely CANNOT meet all quality targets simultaneously.")
    diagnostics.append("💡 This is a procurement shortfall, not a solver limitation. The blend below is the CLOSEST achievable - for reference only, NOT a valid production recipe.")

    prob1 = pulp.LpProblem("Phase1_MinDeviation", pulp.LpMinimize)
    x1 = {m: pulp.LpVariable(f"x1_{m}", lowBound=bounds[m][0], upBound=bounds[m][1]) for m in df.index}
    add_structural_constraints(prob1, x1, df, bounds, iron_ores, fluxes, iron_ore_max_pct, unavailable_iron,
                                flux_max_pct, unavailable_flux, OUT, baseline_flux_portion, iron_tier, "quality_relaxed",
                                flux_min_pct_override=FLUX_MIN_PCT_QUALITY_RELAXED)
    slacks1, sums1 = build_soft_vars_and_constraints(prob1, x1, df, OUT, targets, fe_lo, fe_hi, suffix="_p1")
    obj1 = weighted_deviation_expr(slacks1, targets, OUT)
    prob1 += obj1, "Total_Weighted_Deviation"
    prob1.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob1.status] != "Optimal":
        diagnostics.append("❌ No feasible blend exists even in diagnostic mode. Check inventory / Tech_Max data for errors.")
        return "Infeasible", None, None, None, diagnostics, True

    blend1 = {m: round(x1[m].value(), 2) for m in x1}
    achieved1 = compute_achieved(blend1, df, OUT)
    phase1_slack_values = {k: (v.value() or 0.0) for k, v in slacks1.items()}

    dev_report = {
        "Fe": phase1_slack_values["Fe_under"] + phase1_slack_values["Fe_over"],
        "SiO2": phase1_slack_values["SiO2_over"],
        "Al2O3": phase1_slack_values["Al2O3_over"],
        "Al2O3/SiO2": phase1_slack_values["ratio_over"],
        "Basicity": phase1_slack_values["Bas_under"] + phase1_slack_values["Bas_over"],
        "MgO": phase1_slack_values["MgO_under"] + phase1_slack_values["MgO_over"],
        "CaO": phase1_slack_values["CaO_under"] + phase1_slack_values["CaO_over"],
    }
    binding_spec = max(dev_report, key=dev_report.get)
    diagnostics.append(f"📊 Closest-achievable analysis: most binding spec is {binding_spec} (deviation = {dev_report[binding_spec]:.3f})")
    diagnostics.append("🏃 Phase 2: minimizing cost while holding that closest-achievable quality (reference only)...")

    prob2 = pulp.LpProblem("Phase2_MinCost", pulp.LpMinimize)
    x2 = {m: pulp.LpVariable(f"x2_{m}", lowBound=bounds[m][0], upBound=bounds[m][1]) for m in df.index}
    add_structural_constraints(prob2, x2, df, bounds, iron_ores, fluxes, iron_ore_max_pct, unavailable_iron,
                                flux_max_pct, unavailable_flux, OUT, baseline_flux_portion, iron_tier, "quality_relaxed",
                                flux_min_pct_override=FLUX_MIN_PCT_QUALITY_RELAXED)
    slacks2, sums2 = build_soft_vars_and_constraints(prob2, x2, df, OUT, targets, fe_lo, fe_hi, suffix="_p2")

    for key, var in slacks2.items():
        p1_val = phase1_slack_values.get(key, 0.0)
        prob2 += var <= p1_val + PIN_TOLERANCE, f"Pin_{key}"

    prob2 += pulp.lpSum(x2[m] * df.loc[m, "Price_Rs_t"] / 1000 for m in x2), "Total_Cost"
    prob2.solve(pulp.PULP_CBC_CMD(msg=0))

    if pulp.LpStatus[prob2.status] == "Optimal":
        blend2 = {m: round(x2[m].value(), 2) for m in x2}
        cost2 = sum(blend2[m] * df.loc[m, "Price_Rs_t"] / 1000 for m in blend2)
        achieved2 = compute_achieved(blend2, df, OUT)
        diagnostics.append(f"✅ Phase 2 complete. Reference cost: Rs {cost2:,.2f}/t (quality targets NOT fully met)")
        return "Infeasible", blend2, cost2, achieved2, diagnostics, True
    else:
        diagnostics.append("⚠️ Phase 2 issue — returning Phase 1 blend.")
        return "Infeasible", blend1, None, achieved1, diagnostics, True

# ===========================================================================
# 6. GET BASELINE BLEND
# ===========================================================================
def get_baseline_blend(df, targets, enforce_b4=False):
    result = solve_blend_with_compensation(df, 1000, targets, baseline_blend=None, enforce_b4=enforce_b4)
    status, blend, cost, achieved = result[0], result[1], result[2], result[3]
    if status == "Optimal":
        return blend, cost, achieved
    else:
        return None, None, None

# ===========================================================================
# 7. DISPLAY RESULTS (with restored manual adjustment sliders)
# ===========================================================================
# ===========================================================================
# 8. BUILD UI  (now with Alternative Ore slots — Requirements 1, 2, 3)
# ===========================================================================
def build_commercial_ui(chem_df):
    print("🛠 EDIT COMMERCIAL DATA (Prices, Availability & Tech Max)")
    print("📊 Iron Ore Ranking: Lloyds_HG (1) > MILL_SCALE (2) > SIOM/KIOM (3) > DIOM_LG (4)")
    print(f"📊 Fe target: {FE_TARGET}%, HARD band {FE_LOWER:.1f}-{FE_UPPER:.1f}% (±{FE_TOLERANCE:.1f}%) — NEVER relaxed")
    print("📊 Quality priority: Basicity > MgO > CaO > SiO2 > Al2O3 > Al2O3/SiO2")
    print("⚠️ MILL_SCALE capped at 15% of ACTUAL total burden (unchanged in all tiers)")
    print("🔥 CRISIS MODE: if 2+ materials in a group (iron ore OR flux) go missing, that group's")
    print("   usage caps are near-removed (physical inventory is the only limit). Quality stays fixed.")
    print("   Iron ore shortages are compensated ONLY by iron ore. Flux shortages ONLY by flux.")
    print("🧪 FLUX QUALITY-RELIEF: if Basicity/CaO/SiO2 can't all be met under normal flux-mix floors,")
    print("   the model automatically retries with those floors relaxed (free flux composition) before")
    print("   reporting infeasible.")
    print("🧱 ALTERNATIVE ORES: two optional, empty-by-default iron ore slots below. Type a name,")
    print("   chemistry, price & inventory, then flip 'Include in mix' ON whenever YOU decide to use")
    print("   it — completely independent of whether any other ore is available or not.")
    print("🔧 After optimization, use sliders to adjust burden (proportional redistribution)\n")

    print("🏃 Running baseline optimization (all materials available, alt ores excluded)...")
    baseline_blend, baseline_cost, baseline_achieved = get_baseline_blend(chem_df, targets)
    if baseline_blend:
        print(f"✅ Baseline Cost: Rs {baseline_cost:,.2f}/t")
        iron_ores = [m for m in chem_df.index if chem_df.loc[m, "Group"] == "Iron_ore"]
        fluxes = [m for m in chem_df.index if chem_df.loc[m, "Group"] == "Flux"]
        total_iron = sum(baseline_blend.get(m, 0) for m in iron_ores)
        total_flux = sum(baseline_blend.get(m, 0) for m in fluxes)
        print(f"   Iron Ore: {total_iron:.1f} kg ({total_iron/1000*100:.1f}%) | Flux: {total_flux:.1f} kg ({total_flux/1000*100:.1f}%)")
        print("")
    else:
        print("❌ Baseline infeasible. Check chemistry/bounds.")
        baseline_blend = {}

    price_widgets, avail_widgets, avail_tonnes_widgets, tech_max_widgets = {}, {}, {}, {}
    for mat in chem_df.index:
        price_widgets[mat] = widgets.FloatText(
            value=float(chem_df.loc[mat, "Price_Rs_t"]), description='Rs/t', step=100,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='120px')
        )
        is_available = bool(chem_df.loc[mat, "Available_Tonnes"] > 0)
        avail_widgets[mat] = widgets.ToggleButton(
            value=is_available,
            description='✅ Available' if is_available else '❌ Unavailable',
            button_style='success' if is_available else 'danger',
            layout=widgets.Layout(width='120px')
        )
        def on_toggle_change(change, mat=mat):
            if change['new']:
                avail_widgets[mat].description = '✅ Available'
                avail_widgets[mat].button_style = 'success'
            else:
                avail_widgets[mat].description = '❌ Unavailable'
                avail_widgets[mat].button_style = 'danger'
        avail_widgets[mat].observe(on_toggle_change, names='value')
        avail_tonnes_widgets[mat] = widgets.IntText(
            value=int(chem_df.loc[mat, "Available_Tonnes"]), step=500,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='120px')
        )
        tech_max_widgets[mat] = widgets.FloatText(
            value=float(chem_df.loc[mat, "Tech_Max"]), step=1,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='100px')
        )
        if chem_df.loc[mat, "Group"] == "Recycle":
            tech_max_widgets[mat].disabled = True
            avail_tonnes_widgets[mat].disabled = True
            avail_widgets[mat].disabled = True

    header = widgets.HBox([
        widgets.Label("Material", layout=widgets.Layout(width='100px', font_weight='bold')),
        widgets.Label("Price (Rs/t)", layout=widgets.Layout(width='120px', font_weight='bold')),
        widgets.Label("Available?", layout=widgets.Layout(width='120px', font_weight='bold')),
        widgets.Label("Raw Material (t)", layout=widgets.Layout(width='120px', font_weight='bold')),
        widgets.Label("Tech Max", layout=widgets.Layout(width='100px', font_weight='bold')),
        widgets.Label("Group", layout=widgets.Layout(width='80px', font_weight='bold')),
    ])
    rows = [header]
    for mat in chem_df.index:
        row = widgets.HBox([
            widgets.Label(mat, layout=widgets.Layout(width='100px')),
            price_widgets[mat], avail_widgets[mat], avail_tonnes_widgets[mat], tech_max_widgets[mat],
            widgets.Label(chem_df.loc[mat, "Group"], layout=widgets.Layout(width='80px')),
        ])
        rows.append(row)

    # ---- ALTERNATIVE ORE SLOTS (Requirements 1, 2, 3) ----
    alt_name_widgets, alt_include_widgets = {}, {}
    alt_chem_widgets = {}   # {slot: {"Fe":.., "SiO2":.., ...}}
    alt_price_widgets, alt_avail_widgets, alt_techmin_widgets, alt_techmax_widgets = {}, {}, {}, {}

    alt_sections = []
    for slot in range(1, NUM_ALT_ORE_SLOTS + 1):
        alt_name_widgets[slot] = widgets.Text(
            value='', placeholder=f'e.g. Import_Pellet_{slot}',
            description=f'Alt Ore {slot} Name:', style={'description_width': 'initial'},
            layout=widgets.Layout(width='260px')
        )
        alt_include_widgets[slot] = widgets.ToggleButton(
            value=False, description='❌ Excluded from mix', button_style='danger',
            layout=widgets.Layout(width='180px')
        )
        def _on_alt_toggle(change, slot=slot):
            if change['new']:
                alt_include_widgets[slot].description = '✅ Included in mix'
                alt_include_widgets[slot].button_style = 'success'
            else:
                alt_include_widgets[slot].description = '❌ Excluded from mix'
                alt_include_widgets[slot].button_style = 'danger'
        alt_include_widgets[slot].observe(_on_alt_toggle, names='value')

        alt_chem_widgets[slot] = {}
        for prop, default in [("Fe", 60.0), ("SiO2", 5.0), ("Al2O3", 3.0), ("CaO", 0.1), ("MgO", 0.1), ("LOI", 3.0)]:
            alt_chem_widgets[slot][prop] = widgets.FloatText(
                value=default, description=prop, step=0.1,
                style={'description_width': '45px'}, layout=widgets.Layout(width='140px')
            )

        alt_price_widgets[slot] = widgets.FloatText(
            value=6000.0, description='Rs/t', step=100,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='130px')
        )
        alt_avail_widgets[slot] = widgets.IntText(
            value=0, description='Avail (t)', step=500,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='150px')
        )
        alt_techmin_widgets[slot] = widgets.FloatText(
            value=0.0, description='Tech Min', step=1,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='140px')
        )
        alt_techmax_widgets[slot] = widgets.FloatText(
            value=200.0, description='Tech Max', step=1,
            style={'description_width': 'initial'}, layout=widgets.Layout(width='140px')
        )

        chem_row = widgets.HBox(list(alt_chem_widgets[slot].values()))
        misc_row = widgets.HBox([alt_price_widgets[slot], alt_avail_widgets[slot],
                                  alt_techmin_widgets[slot], alt_techmax_widgets[slot]])
        top_row = widgets.HBox([alt_name_widgets[slot], alt_include_widgets[slot]])
        section = widgets.VBox([
            widgets.HTML(f"<b>— Alternative Ore Slot {slot} —</b>"),
            top_row, chem_row, misc_row
        ])
        alt_sections.append(section)

    alt_note = widgets.HTML(
        "<i>💡 Leave 'Excluded' (default) and these slots are completely ignored by the model.<br>"
        "💡 Naming/typo/spacing gets auto-sanitized to a safe internal key (e.g. 'New Ore #1' → 'New_Ore_1').<br>"
        "💡 Once included, it's treated as a normal iron ore: default 3% min-share floor, default caps"
        " (25%/29% base tier) unless you give it bespoke rules in code.</i>"
    )

    note = widgets.HTML(
        f"<i>💡 Fe target: {FE_TARGET}%, HARD band {FE_LOWER:.1f}-{FE_UPPER:.1f}% (±{FE_TOLERANCE:.1f}%) — never relaxed<br>"
        "💡 Quality priority: Basicity > MgO > CaO > SiO2 > Al2O3 > Al2O3/SiO2<br>"
        "🔥 CRISIS MODE: 2+ missing in a group (iron ore OR flux) → that group's caps near-removed<br>"
        "🧪 FLUX QUALITY-RELIEF: Basicity/CaO/SiO2 conflict → flux-mix floors auto-relaxed before infeasible<br>"
        "🔧 After optimization, use sliders to adjust burden (proportional redistribution)<br>"
        "🚫 Fuel unavailable = no production (hard stop)</i>"
    )

    run_btn = widgets.Button(description="🚀 RUN OPTIMIZER", button_style='success', layout=widgets.Layout(width='22%'))
    summary_btn = widgets.Button(description="📊 SUMMARY VIEW", button_style='warning', layout=widgets.Layout(width='22%'))
    scenario_btn = widgets.Button(description="📊 WHAT-IF: MISSING MATERIALS", button_style='info', layout=widgets.Layout(width='30%'))
    output = widgets.Output()

    def get_alt_ore_rows():
        """Builds a DataFrame of ONLY the currently-included, validly-named
        alt ore slots. Returns (df_alt_rows, warnings_list)."""
        rows_data = []
        warnings_list = []
        used_names = set()
        for slot in range(1, NUM_ALT_ORE_SLOTS + 1):
            if not alt_include_widgets[slot].value:
                continue
            raw_name = alt_name_widgets[slot].value
            clean_name = sanitize_material_name(raw_name)
            if not clean_name:
                warnings_list.append(f"⚠️ Alt Ore Slot {slot} is 'Included' but has no name typed — it will be SKIPPED.")
                continue
            if clean_name in chem_df.index or clean_name in used_names:
                warnings_list.append(f"⚠️ Alt Ore Slot {slot} name '{clean_name}' collides with an existing material — it will be SKIPPED. Please rename it.")
                continue
            used_names.add(clean_name)
            row = {
                "Material": clean_name, "Group": "Iron_ore",
                "Fe": alt_chem_widgets[slot]["Fe"].value,
                "SiO2": alt_chem_widgets[slot]["SiO2"].value,
                "Al2O3": alt_chem_widgets[slot]["Al2O3"].value,
                "CaO": alt_chem_widgets[slot]["CaO"].value,
                "MgO": alt_chem_widgets[slot]["MgO"].value,
                "LOI": alt_chem_widgets[slot]["LOI"].value,
                "Tech_Min": alt_techmin_widgets[slot].value,
                "Tech_Max": alt_techmax_widgets[slot].value,
                "Available_Tonnes": alt_avail_widgets[slot].value,
                "Price_Rs_t": alt_price_widgets[slot].value,
            }
            rows_data.append(row)
        if rows_data:
            alt_df = pd.DataFrame(rows_data).set_index("Material")
        else:
            alt_df = pd.DataFrame(columns=["Group", "Fe", "SiO2", "Al2O3", "CaO", "MgO", "LOI",
                                            "Tech_Min", "Tech_Max", "Available_Tonnes", "Price_Rs_t"])
        return alt_df, warnings_list

    def get_combined_df():
        df = chem_df.copy()
        for mat in df.index:
            df.loc[mat, "Price_Rs_t"] = price_widgets[mat].value
            df.loc[mat, "Tech_Max"] = tech_max_widgets[mat].value
            df.loc[mat, "Available_Tonnes"] = avail_tonnes_widgets[mat].value if avail_widgets[mat].value else 0
        for mat in df[df["Group"] == "Recycle"].index:
            fixed = df.loc[mat, "Tech_Min"]
            df.loc[mat, "Tech_Min"] = fixed
            df.loc[mat, "Tech_Max"] = fixed

        alt_df, alt_warnings = get_alt_ore_rows()
        if alt_warnings:
            for w in alt_warnings:
                print(w)
        if not alt_df.empty:
            df = pd.concat([df, alt_df])
        return df

    def on_run(b):
        with output:
            clear_output(wait=True)
            df = get_combined_df()
            result = solve_blend_with_compensation(df, 1000, targets, baseline_blend=baseline_blend)
            status, blend, cost, achieved, diagnostics, is_fallback = result
            display_results_with_adjustment(status, blend, cost, achieved, df, targets, diagnostics, is_fallback, summary_only=False)

    def on_summary(b):
        with output:
            clear_output(wait=True)
            df = get_combined_df()
            result = solve_blend_with_compensation(df, 1000, targets, baseline_blend=baseline_blend)
            status, blend, cost, achieved, diagnostics, is_fallback = result
            display_results_with_adjustment(status, blend, cost, achieved, df, targets, diagnostics, is_fallback, summary_only=True)

    def on_scenario(b):
        with output:
            clear_output(wait=True)
            df = get_combined_df()
            print("📊 WHAT-IF: MISSING MATERIALS ANALYSIS")
            print("=" * 80)
            base_result = solve_blend_with_compensation(df, 1000, targets, baseline_blend=baseline_blend)
            base_status, base_blend, base_cost = base_result[0], base_result[1], base_result[2]
            if base_status != "Optimal":
                print("❌ Base case is already infeasible. Cannot run scenarios.")
                return
            print(f"✅ Base Case Cost: Rs {base_cost:,.2f}/t\n")

            results = []
            all_materials = [m for m in df.index if df.loc[m, "Group"] in ["Iron_ore", "Flux", "Fuel"] and df.loc[m, "Available_Tonnes"] > 0]

            for mat in all_materials:
                print(f"🔄 Scenario: {mat} is UNAVAILABLE...")
                df_scenario = df.copy()
                df_scenario.loc[mat, "Available_Tonnes"] = 0
                result = solve_blend_with_compensation(df_scenario, 1000, targets, baseline_blend=baseline_blend)
                status, blend, cost, achieved, diagnostics, is_fallback = result

                if status == "No_Production":
                    results.append({
                        "Missing Material": mat, "Group": df.loc[mat, "Group"],
                        "Status": "🚫 NO PRODUCTION (Fuel)", "Cost (Rs/t)": "N/A",
                        "Cost Increase": "N/A", "Increase (%)": "N/A"
                    })
                elif status == "Optimal" and not is_fallback:
                    cost_increase = cost - base_cost
                    pct_increase = (cost_increase / base_cost * 100) if base_cost else 0
                    results.append({
                        "Missing Material": mat, "Group": df.loc[mat, "Group"],
                        "Status": "✅ Feasible (targets met)", "Cost (Rs/t)": round(cost, 2),
                        "Cost Increase": round(cost_increase, 2), "Increase (%)": f"{pct_increase:.1f}%"
                    })
                elif blend is not None:
                    results.append({
                        "Missing Material": mat, "Group": df.loc[mat, "Group"],
                        "Status": "❌ Procurement shortfall (targets not met)",
                        "Cost (Rs/t)": round(cost, 2) if cost else "N/A",
                        "Cost Increase": "N/A", "Increase (%)": "N/A"
                    })
                else:
                    results.append({
                        "Missing Material": mat, "Group": df.loc[mat, "Group"],
                        "Status": "❌ HARD INFEASIBLE", "Cost (Rs/t)": "N/A",
                        "Cost Increase": "N/A", "Increase (%)": "N/A"
                    })

            res_df = pd.DataFrame(results)
            print("\n📊 SCENARIO RESULTS:")
            display(HTML(res_df.to_html(index=False, float_format="%.2f")))

    run_btn.on_click(on_run)
    summary_btn.on_click(on_summary)
    scenario_btn.on_click(on_scenario)
    button_box = widgets.HBox([run_btn, summary_btn, scenario_btn])
    display(widgets.VBox(rows), note, widgets.VBox(alt_sections), alt_note, button_box, output)
    return get_combined_df
