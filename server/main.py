# main.py
# FastAPI backend for the Policy Sandbox pipeline
# ------------------------------------------------
# What it does, per request:
# 1) Parse policy from frontend
# 2) Train RandomForest on policy3.csv (fresh each run)
# 3) Load 50,000 agents and clean columns
# 4) GA: generate 200 policies around base policy
# 5) Tweak/enhance candidates and pick top 15 (reach / budget / balanced)
# 6) Simulate 30-year adoption trajectories
# 7) Compute statewise reach (final year) and shift vs base policy
# 8) Return JSON only (frontend can plot directly)

from __future__ import annotations

import os
import json
import math
import random
import logging
from typing import Dict, Any, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# -----------------------------
# Config: file paths / toggles
# -----------------------------
POLICIES_CSV = os.getenv("POLICIES_CSV", "policy3.csv")
AGENTS_CSV = os.getenv("AGENTS_CSV", "agents_50000_balanced.csv")

# GA / Simulation constants
POP_SIZE = 200
N_GENERATIONS = 20
MUTATION_RATE = 0.20
RESEED_PROB = 0.05
YEARS = 5
TOP_N = 5
FEATURES = [
    "Provider Type", "Target Group", "Monthly Premium", "Annual Premium",
    "Coverage Amount", "Hospital Network Size", "Claim Ratio",
    "Exclusions", "Budget", "Statewise Spread"
]
NUMERIC_MUTATE_INFO = {
    "Monthly Premium": {"min": 10},
    "Annual Premium": {"min": 100},
    "Coverage Amount": {"min": 50000},
    "Hospital Network Size": {"min": 10},
    "Budget": {"min": 100000},
}

# Macro evolution constants
AWARENESS_YEARLY_INCREASE_URBAN = 0.6
AWARENESS_YEARLY_INCREASE_RURAL = 0.3
INFRA_GROWTH_URBAN = 0.015
INFRA_GROWTH_RURAL = 0.01
INCOME_GROWTH_BASE = 1.06
INFLATION_BASE = 1.04

# Optional state priors (fallbacks used if state not present)
STATE_POLLUTION = {
    "Delhi": 90, "Uttar Pradesh": 80, "Bihar": 75, "Punjab": 70, "Rajasthan": 65,
    "Maharastra": 55, "Tamil Nadu": 40, "Kerala": 35, "Himachal Pradesh": 20, "Sikkim": 15
}
STATE_SANITATION = {
    "Delhi": 60, "Uttar Pradesh": 45, "Bihar": 40, "Punjab": 65, "Rajasthan": 50,
    "Maharastra": 70, "Tamil Nadu": 75, "Kerala": 85, "Himachal Pradesh": 90, "Sikkim": 92
}
STATE_OBESITY = {
    "Delhi": 18, "Uttar Pradesh": 12, "Bihar": 10, "Punjab": 20, "Rajasthan": 14,
    "Maharastra": 16, "Tamil Nadu": 15, "Kerala": 17, "Himachal Pradesh": 11, "Sikkim": 9
}
STATE_DEPRESSION_RATE = {
    "Delhi": 8, "Uttar Pradesh": 10, "Bihar": 9, "Punjab": 7, "Rajasthan": 8,
    "Maharastra": 9, "Tamil Nadu": 7, "Kerala": 6, "Himachal Pradesh": 5, "Sikkim": 4
}
STATE_SUICIDE_RATE = {
    "Delhi": 10, "Uttar Pradesh": 15, "Bihar": 14, "Punjab": 18, "Rajasthan": 12,
    "Maharastra": 13, "Tamil Nadu": 11, "Kerala": 9, "Himachal Pradesh": 6, "Sikkim": 4
}
STATE_CLIMATE_RISK = {
    "Delhi": 0.2, "Uttar Pradesh": 0.5, "Bihar": 0.6, "Punjab": 0.4, "Rajasthan": 0.7,
    "Maharastra": 0.5, "Tamil Nadu": 0.45, "Kerala": 0.55, "Himachal Pradesh": 0.2, "Sikkim": 0.15
}

DEFAULT_POLLUTION, DEFAULT_SANITATION = 50, 60
DEFAULT_OBESITY, DEFAULT_DEPRESSION = 12, 8
DEFAULT_SUICIDE, DEFAULT_CLIMATE = 10, 0.4


# -----------------------------
# FastAPI app + CORS
# -----------------------------
app = FastAPI(title="Policy Sandbox API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


# -----------------------------
# Request/Response models
# -----------------------------
class PolicyLines(BaseModel):
    Provider_Type: Optional[int] = Field(None, description="Provider Type code")
    Target_Group: Optional[int] = Field(None, description="Target Group code")
    Monthly_Premium: Optional[float] = Field(None, description="Monthly Premium")
    Annual_Premium: Optional[float] = Field(None, description="Annual Premium")
    Coverage_Amount: Optional[float] = Field(None, description="Coverage Amount")
    Hospital_Network_Size: Optional[int] = Field(None, description="Hospital Network Size")
    Claim_Ratio: Optional[int] = Field(None, description="Claim Ratio")
    Exclusions: Optional[int] = Field(None, description="Exclusions code")
    Budget: Optional[float] = Field(None, description="Budget")
    Statewise_Spread: Optional[int] = Field(None, description="Statewise Spread code")

    @validator(
        "Monthly_Premium",
        "Annual_Premium",
        "Coverage_Amount",
        "Budget",
        pre=True,
    )
    def parse_float_fields(cls, v):
        """Converts values to float, handling empty strings or None."""
        if v is None or v == "":
            return 0.0
        return float(v)

    @validator(
        "Provider_Type",
        "Target_Group",
        "Hospital_Network_Size",
        "Claim_Ratio",
        "Exclusions",
        "Statewise_Spread",
        pre=True,
    )
    def parse_int_fields(cls, v):
        """Converts values to int, handling empty strings or None."""
        if v is None or v == "":
            return 0
        return int(v)


class SimulateRequest(BaseModel):
    policy: Optional[Dict[str, Any]] = Field(default=None)
    policy_lines: Optional[PolicyLines] = Field(default=None)

    @validator("policy_lines", always=True)
    def at_least_one(cls, v, values):
        policy = values.get("policy")
        if not policy and not v:
            raise ValueError("Provide either 'policy' or 'policy_lines'.")
        return v


class SimulateResponse(BaseModel):
    meta: Dict[str, Any]
    top_policies: List[Dict[str, Any]]
    trajectories: Dict[str, List[float]]
    statewise_reach_final_year: Dict[str, Dict[str, Any]]
    shift_vs_base: Dict[str, Any]


# -----------------------------
# Data loading & cleaning
# -----------------------------
def load_policies_df(path: str) -> pd.DataFrame:
    logger.info("Attempting to load policies data...")
    df = pd.read_csv(path)
    logger.info(f"Successfully loaded {len(df)} policies from '{path}'.")
    return df


def load_agents_df(path: str) -> pd.DataFrame:
    logger.info("Attempting to load agents data...")
    df = pd.read_csv(path)
    # Clean columns
    df.columns = (
        df.columns
        .str.strip().str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("₹", "inr", regex=False)
        .str.replace("(", "", regex=False)
        .str.replace(")", "", regex=False)
    )
    # Literacy numeric helper
    if "literacy" in df.columns:
        if df["literacy"].dtype == "object":
            df["literacy_num"] = df["literacy"].map(
                {"Literate": 100.0, "Illiterate": 0.0}
            ).fillna(50.0)
        else:
            df["literacy_num"] = pd.to_numeric(df["literacy"], errors="coerce").fillna(50.0)
    else:
        df["literacy_num"] = 50.0
    logger.info(f"Successfully loaded and cleaned {len(df)} agents from '{path}'.")
    return df


# -----------------------------
# Model: train fresh each call
# -----------------------------
def train_rf_on_policies(policies_df: pd.DataFrame) -> Tuple[RandomForestRegressor, Dict[str, float]]:
    logger.info("Starting RandomForest model training...")
    X = policies_df.drop(columns=["Policy Name", "Reach", "Benefit Score"], errors="ignore")
    y = policies_df["Reach"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, y_pred))
    metrics = {"rmse": rmse, "r2": r2, "n_train": int(len(X_train)), "n_test": int(len(X_test))}
    logger.info(f"RandomForest training complete. Metrics: RMSE={rmse:.2f}, R2={r2:.2f}")
    return rf, metrics


# -----------------------------
# GA helpers
# -----------------------------
def safe_get_rand_choice(colname: str, policies_df: pd.DataFrame):
    if colname not in policies_df.columns:
        return None
    vals = policies_df[colname].dropna().unique().tolist()
    return random.choice(vals) if vals else None


def initialize_population(base_policy: Dict[str, Any], policies_df: pd.DataFrame, pop_size=POP_SIZE) -> pd.DataFrame:
    logger.info(f"Initializing GA population of size {pop_size}...")
    rows = []
    for _ in range(pop_size):
        cand = dict(base_policy)
        # ensure all features present
        for feat in FEATURES:
            if feat not in cand:
                val = safe_get_rand_choice(feat, policies_df)
                cand[feat] = val if val is not None else (NUMERIC_MUTATE_INFO.get(feat, {}).get("min", 0) if feat in NUMERIC_MUTATE_INFO else 0)
        # numeric mutate
        for num_feat in NUMERIC_MUTATE_INFO:
            val = cand.get(num_feat, NUMERIC_MUTATE_INFO[num_feat]["min"])
            try:
                val = float(val)
            except Exception:
                # fallback to median if available
                val = float(policies_df[num_feat].median()) if num_feat in policies_df.columns else NUMERIC_MUTATE_INFO[num_feat]["min"]
            factor = np.random.uniform(0.6, 1.8)
            cand[num_feat] = int(max(NUMERIC_MUTATE_INFO[num_feat]["min"], val * factor))
        # categorical random flip
        for cat in ["Provider Type", "Target Group", "Statewise Spread", "Exclusions"]:
            if random.random() < 0.15:
                rv = safe_get_rand_choice(cat, policies_df)
                if rv is not None:
                    cand[cat] = rv
        rows.append({k: cand[k] for k in FEATURES})
    pop = pd.DataFrame(rows, columns=FEATURES)
    for c in NUMERIC_MUTATE_INFO:
        if c in pop.columns:
            pop[c] = pd.to_numeric(pop[c], errors="coerce").fillna(NUMERIC_MUTATE_INFO[c]["min"]).astype(float)
    logger.info("GA population initialized.")
    return pop


def fitness_function(pop_df: pd.DataFrame, model: RandomForestRegressor) -> pd.DataFrame:
    df = pop_df.copy()
    X = df[FEATURES].copy()
    for col in X.columns:
        if col in NUMERIC_MUTATE_INFO:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(NUMERIC_MUTATE_INFO[col]["min"]).astype(float)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(0).astype(float)
    preds = model.predict(X)
    df["Predicted Reach"] = preds
    df["Fitness"] = df["Predicted Reach"] - 0.001 * df["Budget"]
    return df


def select_parents(pop_df: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    k = 5
    p1 = pop_df.sample(n=k, replace=True).sort_values("Fitness", ascending=False).iloc[0]
    p2 = pop_df.sample(n=k, replace=True).sort_values("Fitness", ascending=False).iloc[0]
    return p1.to_dict(), p2.to_dict()


def crossover(p1: Dict[str, Any], p2: Dict[str, Any]) -> Dict[str, Any]:
    child = {}
    for feat in FEATURES:
        child[feat] = p1.get(feat) if random.random() < 0.5 else p2.get(feat)
    return child


def mutate(child: Dict[str, Any], base_policy: Dict[str, Any], policies_df: pd.DataFrame) -> Dict[str, Any]:
    if random.random() < RESEED_PROB:
        return initialize_population(base_policy, policies_df, pop_size=1).iloc[0].to_dict()
    for feat in NUMERIC_MUTATE_INFO:
        if random.random() < MUTATION_RATE:
            cur = float(child.get(feat, NUMERIC_MUTATE_INFO[feat]["min"]))
            factor = np.random.uniform(0.5, 2.0)
            child[feat] = int(max(NUMERIC_MUTATE_INFO[feat]["min"], cur * factor))
    for cat in ["Provider Type", "Target Group", "Statewise Spread", "Exclusions"]:
        if random.random() < 0.08:
            rv = safe_get_rand_choice(cat, policies_df)
            if rv is not None:
                child[cat] = rv
    return {k: (float(v) if k in NUMERIC_MUTATE_INFO else v) for k, v in child.items()}

def run_ga(base_policy: Dict[str, Any], model: RandomForestRegressor, policies_df: pd.DataFrame,
           n_generations=N_GENERATIONS, pop_size=POP_SIZE) -> pd.DataFrame:
    logger.info(f"Starting Genetic Algorithm: {n_generations} generations, pop size {pop_size}")
    
    # Start with an initial population and evaluate its fitness immediately
    population = initialize_population(base_policy, policies_df, pop_size)
    
    for i in range(n_generations):
        # FIRST evaluate fitness for the current population
        population = fitness_function(population, model)
        
        new_pop_list = []
        
        # Select elites (now we have the Fitness column)
        K_elite = max(1, int(0.02 * pop_size))
        elites = population.sort_values("Fitness", ascending=False).head(K_elite)
        for _, r in elites.iterrows():
            new_pop_list.append(r[FEATURES].to_dict())
            
        # Create a new population through selection, crossover, and mutation
        while len(new_pop_list) < pop_size:
            p1, p2 = select_parents(population)
            child = crossover(p1, p2)
            child = mutate(child, base_policy, policies_df)
            new_pop_list.append(child)
            
        # Create a new DataFrame from the new population list
        population = pd.DataFrame(new_pop_list, columns=FEATURES)

        # Log generation progress
        if i % 5 == 0:
            avg_fitness = population.get("Fitness", pd.Series([0])).mean() if "Fitness" in population.columns else 0
            logger.info(f"Generation {i+1}/{n_generations} complete. Avg fitness: {avg_fitness:.2f}")

    # After all generations, evaluate the final population
    evaluated = fitness_function(population, model)
    logger.info("Genetic Algorithm complete. Identifying top policies...")
    return evaluated.sort_values("Fitness", ascending=False).reset_index(drop=True)


def get_pareto_front(pop_df: pd.DataFrame) -> pd.DataFrame:
    pareto = []
    for _, row in pop_df.iterrows():
        dominated = False
        for __, other in pop_df.iterrows():
            if (other["Predicted Reach"] >= row["Predicted Reach"] and
                other["Budget"] <= row["Budget"] and
                (other["Predicted Reach"] > row["Predicted Reach"] or other["Budget"] < row["Budget"])):
                dominated = True
                break
        if not dominated:
            pareto.append(row)
    return pd.DataFrame(pareto)


# -----------------------------
# Simulation helpers
# -----------------------------
def tweak_policies(base_policy: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
    tw = []
    tw.append(("Baseline", base_policy.copy()))
    p1 = base_policy.copy(); p1["Annual Premium"] = int(p1["Annual Premium"] * 0.8); tw.append(("Lower Premium -20%", p1))
    p2 = base_policy.copy(); p2["Annual Premium"] = int(p2["Annual Premium"] * 1.2); tw.append(("Higher Premium +20%", p2))
    p3 = base_policy.copy(); p3["Exclusions"] = 0; tw.append(("No Exclusions", p3))
    p4 = base_policy.copy(); p4["Coverage Amount"] = int(p4["Coverage Amount"] * 1.5); tw.append(("Higher Coverage +50%", p4))
    p5 = base_policy.copy(); p5["Target Group"] = 0; tw.append(("All Citizens", p5))
    return tw


def infer_state_area_params(agents_df: pd.DataFrame):
    state_params = {}
    grouped = agents_df.groupby("state")

    for st, g in grouped:
        mean_income = g["income_inr"].median() if "income_inr" in g.columns else 0.0

        # Awareness proxy
        if "policy_interest" in g.columns:
            awareness_vals = g["policy_interest"].astype(str).apply(lambda x: len(x.split(",")) if x.strip() != "" else 0)
            mean_awareness = float(awareness_vals.mean())
        elif "literacy" in g.columns:
            mean_awareness = float(g["literacy"].mean())
        else:
            mean_awareness = 50.0

        income_growth = INCOME_GROWTH_BASE if mean_income > 80000 else (INCOME_GROWTH_BASE - 0.01)
        infra_growth = INFRA_GROWTH_URBAN if (("location" in g.columns) and (g["location"].mode()[0] == "urban")) else INFRA_GROWTH_RURAL
        insured_ratio = np.mean((g.get("is_insured", pd.Series([])) == "Yes") | (g.get("is_insured", pd.Series([])) == True))
        subsidy_level = 0.1 if insured_ratio > 0.5 else 0.02

        pollution = STATE_POLLUTION.get(st, DEFAULT_POLLUTION)
        sanitation = STATE_SANITATION.get(st, DEFAULT_SANITATION)
        obesity = STATE_OBESITY.get(st, DEFAULT_OBESITY)
        depression = STATE_DEPRESSION_RATE.get(st, DEFAULT_DEPRESSION)
        suicide = STATE_SUICIDE_RATE.get(st, DEFAULT_SUICIDE)
        climate = STATE_CLIMATE_RISK.get(st, DEFAULT_CLIMATE)

        state_params[st] = {
            "income_growth": income_growth,
            "infra_growth": infra_growth,
            "awareness_base": mean_awareness,
            "subsidy_level": subsidy_level,
            "pollution": pollution,
            "sanitation": sanitation,
            "obesity": obesity,
            "depression": depression,
            "suicide": suicide,
            "climate_risk": climate
        }

    area_params = {
        "urban": {"awareness_growth": AWARENESS_YEARLY_INCREASE_URBAN / 100, "infra_growth": INFRA_GROWTH_URBAN, "income_adj": 1.02},
        "rural": {"awareness_growth": AWARENESS_YEARLY_INCREASE_RURAL / 100, "infra_growth": INFRA_GROWTH_RURAL, "income_adj": 0.99}
    }
    return state_params, area_params


def evolve_agent(agent_row: pd.Series, year: int, state_params, area_params, policy: Dict[str, Any],
                 inflation_factor: float, gdp_growth_factor: float):
    a = agent_row
    st = a.get("state")
    loc = a.get("location", "rural")

    stp = state_params.get(st, {
        "income_growth": INCOME_GROWTH_BASE, "infra_growth": INFRA_GROWTH_RURAL,
        "awareness_base": float(a.get("literacy_num", 50.0)), "subsidy_level": 0.01,
        "pollution": DEFAULT_POLLUTION, "sanitation": DEFAULT_SANITATION,
        "obesity": DEFAULT_OBESITY, "depression": DEFAULT_DEPRESSION,
        "suicide": DEFAULT_SUICIDE, "climate_risk": DEFAULT_CLIMATE
    })
    ar = area_params.get(loc, area_params["rural"])

    income0 = float(a.get("income_inr", 0.0))
    income = income0 * (stp["income_growth"] ** year) * (1 + (ar.get("income_adj", 1.0) - 1) * 0.01 * year)

    # awareness
    if "policy_interest" in a and isinstance(a["policy_interest"], str):
        awareness_base = len(a["policy_interest"].split(","))
    else:
        awareness_base = float(a.get("literacy", 50.0))
    awareness = min(100.0, awareness_base + (stp["awareness_base"] * 0.002) * year + ar["awareness_growth"] * 100 * year)

    # access
    healthcare_accessibility_score = float(a.get("accessibility_score", 1.0))
    policy_hosp = float(policy.get("Hospital Network Size", 1000))
    infra_scale = (1 + stp["infra_growth"]) ** year * (1 + ar["infra_growth"]) ** year
    access_score = min(5.0, healthcare_accessibility_score * infra_scale + (policy_hosp / 20000.0))

    fin_res = float(a.get("financial_score", 0.3)) * (1 + 0.005 * year)

    base_health_risk = float(a.get("health_risk", 0.05))
    health_score = float(a.get("health_score", 50.0))
    comorbidity_index = np.clip((100.0 - health_score) / 100.0, 0.0, 1.0)

    pollution = stp["pollution"]; sanitation = stp["sanitation"]; obesity = stp["obesity"]
    depression_rate = stp["depression"]; suicide_rate = stp["suicide"]; climate_risk = stp["climate_risk"]

    pollution_multiplier = 1.0 + (pollution / 200.0)
    sanitation_penalty = 1.0 + ((50 - sanitation) / 200.0) if sanitation < 50 else 1.0
    obesity_penalty = 1.0 + (obesity / 500.0)
    climate_penalty = 1.0 + (climate_risk * 0.25)
    comorbidity_penalty = 1.0 + (comorbidity_index * 0.5)

    health_risk = base_health_risk * pollution_multiplier * sanitation_penalty * obesity_penalty * climate_penalty * comorbidity_penalty
    health_risk = float(np.clip(health_risk, 0.0, 1.0))

    mental_health_index = depression_rate / 100.0
    stress_index = suicide_rate / 100.0

    propensity_boost = 0.002 * pollution + 0.5 * comorbidity_index + 0.5 * mental_health_index
    affordability_penalty = 0.001 * pollution + 0.001 * obesity + 0.5 * climate_risk * 0.02

    monthly_spend0 = float(a.get("monthly_spend_(₹)", 0.0))
    monthly_spend = monthly_spend0 * (INFLATION_BASE ** year)

    insured_flag = 1.0 if str(a.get("is_insured")).lower() == "yes" else 0.0
    insured_prob = insured_flag or min(1.0, stp["subsidy_level"] + 0.01 * year + 0.05 * (awareness / 100))

    return {
        "income": income, "awareness": awareness, "access_score": access_score, "fin_res": fin_res,
        "health_risk": health_risk, "mental_health_index": mental_health_index, "stress_index": stress_index,
        "comorbidity_index": comorbidity_index, "propensity_boost": propensity_boost,
        "affordability_penalty": affordability_penalty, "insured_prob": insured_prob,
        "monthly_spend": monthly_spend, "family_size": a.get("family_size", 4),
        "age_group": a.get("age_group"), "gender_head_of_household": a.get("gender_head_of_household"),
        "literacy": a.get("literacy"), "propensity": float(a.get("propensity_score", 0)),
        "state": st, "location": loc,
    }


def decide_adoption(evolved: Dict[str, Any], policy: Dict[str, Any]) -> Tuple[bool, str, float]:
    income = evolved["income"]; awareness = evolved["awareness"]; access = evolved["access_score"]
    fin_res = evolved["fin_res"]; health_risk = evolved["health_risk"]
    mental_index = evolved["mental_health_index"]; comorbidity = evolved["comorbidity_index"]
    propensity = evolved["propensity"] / 100.0 + evolved.get("propensity_boost", 0.0)
    family_size = evolved["family_size"]; age_group = evolved["age_group"]
    gender = evolved["gender_head_of_household"]; literacy = evolved["literacy"]

    annual_premium = float(policy["Annual Premium"]); exclusions = int(policy["Exclusions"])
    target_group = int(policy["Target Group"])

    # Eligibility
    if target_group == 8 and age_group != "senior":
        return False, "Not in target group", 0.0
    if target_group == 19 and str(gender).lower() not in ["female", "f"]:
        return False, "Not in target group", 0.0

    # Affordability
    max_affordable = income * fin_res + 1
    affordability_raw = max_affordable / (annual_premium + 1)
    affordability = affordability_raw - evolved.get("affordability_penalty", 0.0)
    affordability = float(np.clip(affordability, 0.0, 2.0))
    if affordability < 0.02:
        return False, "Unaffordable", 0.0

    # Exclusions (softer)
    exclusion_penalty = 0.0
    PRE_EXISTING = {4, 16, 19, 20, 26, 29}
    MATERNITY = {11, 18, 23}
    COSMETIC = {0, 2, 8, 9, 21, 22, 24, 33, 34}
    if exclusions in PRE_EXISTING and comorbidity > 0.12: exclusion_penalty += 0.15
    if exclusions in MATERNITY and age_group == "adult" and family_size >= 3: exclusion_penalty += 0.1
    if exclusions in COSMETIC: exclusion_penalty += 0.02

    literacy_boost = 0.1 if str(literacy).lower().startswith("lit") else -0.03
    insured_penalty = -0.1 if evolved["insured_prob"] > 0.5 else 0.0
    mental_need_boost = 0.12 * mental_index
    mental_navigation_penalty = -0.05 * mental_index

    base_prob = (
        0.28 * propensity +
        0.22 * (access / 5.0) +
        0.25 * (awareness / 100.0) +
        0.20 * affordability
    )
    base_prob = base_prob + literacy_boost + insured_penalty + mental_need_boost + mental_navigation_penalty - exclusion_penalty
    base_prob += 0.2 * comorbidity
    adoption_prob = float(np.clip(base_prob, 0.0, 0.95))

    adopt = np.random.rand() < adoption_prob
    reason = "Adopted" if adopt else _reason_for_rejection(affordability, awareness, access, exclusion_penalty, propensity, mental_index)
    return adopt, reason, adoption_prob


def _reason_for_rejection(affordability, awareness, access, exclusion_penalty, propensity, mental_index) -> str:
    reasons = {
        "affordability": max(0, 0.3 - affordability),
        "awareness": max(0, 0.4 - (awareness / 100)),
        "access": max(0, 0.2 - (access / 5)),
        "exclusion": exclusion_penalty,
        "propensity": max(0, 0.35 - propensity),
        "mental": max(0, 0.1 - mental_index)
    }
    key = max(reasons.items(), key=lambda x: x[1])[0]
    mapping = {
        "affordability": "Unaffordable",
        "awareness": "Low awareness",
        "access": "Low healthcare access",
        "exclusion": "Unfavorable exclusions",
        "propensity": "Low propensity",
        "mental": "Mental health / navigation barrier"
    }
    return mapping.get(key, "Rejected: Low probability")


def simulate_policy(policy: Dict[str, Any], agents_df: pd.DataFrame, years: int) -> Tuple[List[float], Dict[int, Dict[str, Dict[str, int]]]]:
    """
    Returns:
      - trajectory: list of adoption rates per year
      - breakdowns: {year: {state: {reason: count}}}
    """
    logger.info("Starting long-term simulation...")
    state_params, area_params = infer_state_area_params(agents_df)
    breakdowns = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    traj = []

    for year in range(years):
        adopts = 0
        total = 0
        for _, agent in agents_df.iterrows():
            evolved = evolve_agent(agent, year, state_params, area_params, policy, INFLATION_BASE ** year, INCOME_GROWTH_BASE)
            adopt, reason, _ = decide_adoption(evolved, policy)
            st = evolved["state"]
            breakdowns[year][st][reason] += 1
            adopts += 1 if adopt else 0
            total += 1
        traj.append(adopts / max(1, total))
        logger.info(f"Year {year+1}/{years} complete. Adoption rate: {traj[-1]:.4f}")
    logger.info("Simulation complete.")
    return traj, breakdowns


def pick_top_15(final_pop: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    df = final_pop.copy()
    df["Balanced"] = df["Predicted Reach"] / (df["Budget"] + 1e-9)
    top_reach = df.sort_values("Predicted Reach", ascending=False).head(TOP_N)
    top_budget = df.sort_values("Budget", ascending=True).head(TOP_N)
    top_balanced = df.sort_values("Balanced", ascending=False).head(TOP_N)
    return {"reach": top_reach, "budget": top_budget, "balanced": top_balanced}


def compute_statewise_reach_final_year(breakdowns: Dict[int, Dict[str, Dict[str, int]]]) -> Dict[str, Any]:
    """
    Convert breakdowns (for ONE policy) into statewise Adopted/Rejected counts in final year.
    """
    final_year = max(breakdowns.keys())
    state_data = breakdowns[final_year]
    out = {}
    for st, reasons in state_data.items():
        adopted = int(reasons.get("Adopted", 0))
        rejected = int(sum(c for r, c in reasons.items() if r != "Adopted"))
        total = adopted + rejected
        out[st] = {
            "Adopted": adopted,
            "Rejected": rejected,
            "AdoptionRate": float(adopted / total) if total > 0 else 0.0
        }
    return out


def compute_shift_vs_base(base_policy: Dict[str, Any], candidate_policies: Dict[str, Dict[str, Any]],
                          agents_df: pd.DataFrame, years: int = 1) -> Dict[str, Any]:
    """
    For each candidate policy, compare total adoptions vs base_policy over 'years' (default 1),
    on the same agents. Returns total gain and statewise gain for the last year.
    """
    base_traj, base_break = simulate_policy(base_policy, agents_df, years)
    base_final_year = max(base_break.keys())
    base_state_adopt = {st: reasons.get("Adopted", 0) for st, reasons in base_break[base_final_year].items()}

    out = {}
    for label, pol in candidate_policies.items():
        traj, br = simulate_policy(pol, agents_df, years)
        final_year = max(br.keys())
        cand_state_adopt = {st: reasons.get("Adopted", 0) for st, reasons in br[final_year].items()}

        all_states = set(base_state_adopt.keys()) | set(cand_state_adopt.keys())
        statewise_gain = {st: int(cand_state_adopt.get(st, 0) - base_state_adopt.get(st, 0)) for st in all_states}
        total_gain = int(sum(statewise_gain.values()))
        out[label] = {"total_gain": total_gain, "statewise_gain": statewise_gain}
    return out


# -----------------------------
# Normalization helpers
# -----------------------------
def normalize_policy_from_lines(lines: PolicyLines) -> Dict[str, Any]:
    d = lines.dict(exclude_none=True)
    mapping = {
        "Provider_Type": "Provider Type",
        "Target_Group": "Target Group",
        "Monthly_Premium": "Monthly Premium",
        "Annual_Premium": "Annual Premium",
        "Coverage_Amount": "Coverage Amount",
        "Hospital_Network_Size": "Hospital Network Size",
        "Claim_Ratio": "Claim Ratio",
        "Exclusions": "Exclusions",
        "Budget": "Budget",
        "Statewise_Spread": "Statewise Spread",
    }
    out = {}
    for k, v in d.items():
        out[mapping[k]] = v
    return out


def ensure_policy_features(policy: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(policy)
    for feat in FEATURES:
        p.setdefault(feat, 0)
    # types
    p["Provider Type"] = int(p["Provider Type"])
    p["Target Group"] = int(p["Target Group"])
    p["Monthly Premium"] = float(p["Monthly Premium"])
    p["Annual Premium"] = float(p["Annual Premium"])
    p["Coverage Amount"] = float(p["Coverage Amount"])
    p["Hospital Network Size"] = float(p["Hospital Network Size"])
    p["Claim Ratio"] = float(p["Claim Ratio"])
    p["Exclusions"] = int(p["Exclusions"])
    p["Budget"] = float(p["Budget"])
    p["Statewise Spread"] = int(p["Statewise Spread"])
    return p


# -----------------------------
# API endpoint
# -----------------------------
@app.post("/simulate", response_model=SimulateResponse)
def simulate(req: SimulateRequest):
    logger.info("Received new simulation request.")
    logger.debug(f"Request payload: {req.dict()}")

    # 1) Normalize incoming policy
    if req.policy:
        base_policy = ensure_policy_features(req.policy)
        logger.info("Using 'policy' dictionary from request.")
    elif req.policy_lines:
        base_policy = ensure_policy_features(normalize_policy_from_lines(req.policy_lines))
        logger.info("Using 'policy_lines' object from request.")
    else:
        logger.error("No valid policy data found in request.")
        raise HTTPException(status_code=400, detail="No policy data provided.")

    logger.info(f"Base policy normalized: {base_policy}")

    # 2) Load data
    try:
        policies_df = load_policies_df(POLICIES_CSV)
    except Exception as e:
        logger.error(f"Failed to load policies CSV: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load policies CSV: {e}")
    try:
        agents_df = load_agents_df(AGENTS_CSV)
        agents_df = agents_df.reset_index(drop=True)
    except Exception as e:
        logger.error(f"Failed to load agents CSV: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to load agents CSV: {e}")

    # 3) Train model fresh
    rf, metrics = train_rf_on_policies(policies_df)

    # 4) GA around base policy
    ga_pop = run_ga(base_policy, rf, policies_df)

    # 5) Pareto (optional) then pick top buckets
    logger.info("Identifying top 15 policies across categories...")
    pareto = get_pareto_front(ga_pop) if len(ga_pop) > 0 else ga_pop
    buckets = pick_top_15(pareto if len(pareto) > 0 else ga_pop)
    top_all = pd.concat([df.assign(__bucket__=name) for name, df in buckets.items()], ignore_index=True)
    top_all = top_all.head(15).reset_index(drop=True)
    logger.info(f"Selected {len(top_all)} top policies.")

    # 6) Build policy variants (tweaks) per selected policy and simulate
    trajectories: Dict[str, List[float]] = {}
    statewise_final: Dict[str, Dict[str, Any]] = {}
    label_to_policy: Dict[str, Dict[str, Any]] = {}

    for idx, row in top_all.iterrows():
        base = {k: row[k] for k in FEATURES if k in row}
        variants = tweak_policies(base)
        for label, pol in variants:
            key = f"Policy{idx}-{label}"
            logger.info(f"Simulating policy: {key}")
            traj, br = simulate_policy(pol, agents_df, YEARS)
            trajectories[key] = [float(x) for x in traj]
            statewise_final[key] = compute_statewise_reach_final_year(br)
            label_to_policy[key] = pol

    # 7) Shift vs base_policy (1 year quick compare by adoptions)
    logger.info("Computing shift vs. base policy...")
    shift = compute_shift_vs_base(base_policy, label_to_policy, agents_df, years=1)

    # 8) Top policy objects for cards
    top_policies = []
    for _, r in top_all.iterrows():
        rec = {k: (float(r[k]) if k in NUMERIC_MUTATE_INFO else r[k]) for k in FEATURES if k in r}
        rec["Predicted Reach"] = float(r.get("Predicted Reach", 0))
        rec["Budget"] = float(r.get("Budget", 0))
        rec["Fitness"] = float(r.get("Fitness", 0))
        rec["bucket"] = r.get("__bucket__", "")
        top_policies.append(rec)

    # 9) Build response
    resp = {
        "meta": {
            "model_metrics": metrics,
            "n_agents": int(len(agents_df)),
            "years": YEARS,
            "population_size": POP_SIZE,
            "n_generations": N_GENERATIONS
        },
        "top_policies": top_policies,
        "trajectories": trajectories,
        "statewise_reach_final_year": statewise_final,
        "shift_vs_base": shift
    }
    logger.info("Simulation pipeline complete. Sending response.")
    return resp