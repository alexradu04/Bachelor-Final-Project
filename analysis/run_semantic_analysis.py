from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
import torch
from bert_score import score as bert_score
from scipy import stats
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import paired_cosine_distances
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data.csv"
OUT = ROOT / "outputs" / "semantic"
DATA_OUT = OUT / "data"
TABLE_OUT = OUT / "tables"
FIG_OUT = OUT / "figures"
REPORT_OUT = OUT / "reports"
CACHE_OUT = OUT / "cache"

SEED = 20260527
SOURCE_LABELS = {"human": "Human", "llm": "GPT-4o"}
SOURCE_ORDER = ["GPT-4o", "Human"]
SOURCE_PALETTE = {"GPT-4o": "#1f77b4", "Human": "#ff7f0e"}

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:[.,]\d+)?")
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
NEGATIONS = {
    "no",
    "not",
    "never",
    "none",
    "nobody",
    "nothing",
    "nowhere",
    "neither",
    "nor",
    "cannot",
    "can't",
    "didn't",
    "don't",
    "doesn't",
    "wasn't",
    "weren't",
    "isn't",
    "aren't",
    "won't",
    "wouldn't",
    "couldn't",
    "shouldn't",
}
TEMPORAL_WORDS = {
    "today",
    "yesterday",
    "tomorrow",
    "morning",
    "afternoon",
    "evening",
    "night",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "week",
    "month",
    "year",
    "hour",
    "minute",
    "second",
    "before",
    "after",
    "during",
    "since",
    "ago",
}


@dataclass(frozen=True)
class SemanticConfig:
    sbert_model: str = "sentence-transformers/all-mpnet-base-v2"
    bertscore_model: str = "roberta-base"
    nli_model: str = "cross-encoder/nli-deberta-v3-small"
    sbert_batch_size: int = 16
    bertscore_batch_size: int = 8
    nli_batch_size: int = 8
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    primary_sbert_threshold: float = 0.80
    primary_bertscore_threshold: float = 0.86
    primary_max_contradiction: float = 0.50
    primary_min_entailment: float = 0.05
    strict_sbert_threshold: float = 0.86
    strict_bertscore_threshold: float = 0.89
    strict_max_contradiction: float = 0.33
    strict_min_entailment: float = 0.10
    negation_risk_max_contradiction: float = 0.05
    negation_risk_min_entailment: float = 0.50
    manual_sample_n: int = 160


def ensure_dirs() -> None:
    for path in [DATA_OUT, TABLE_OUT, FIG_OUT, REPORT_OUT, CACHE_OUT]:
        path.mkdir(parents=True, exist_ok=True)


def setup_environment() -> None:
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def normalize_label(value: object) -> str:
    return str(value).strip().lower()


def parse_probability(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    return np.where(numeric > 1, numeric / 100.0, numeric)


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(str(text))]


def number_set(text: str) -> set[str]:
    return {m.group(0).replace(",", ".") for m in NUMBER_RE.finditer(str(text))}


def negation_count(text: str) -> int:
    return sum(1 for tok in tokenize(text) if tok in NEGATIONS)


def temporal_set(text: str) -> set[str]:
    return set(tokenize(text)) & TEMPORAL_WORDS


def load_attempts() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["source"] = df["source"].map(normalize_label)
    df["source_label"] = df["source"].map(SOURCE_LABELS)
    df["rewrite_id"] = df["rewrite_id"].astype(str)
    df["os_id"] = df["os_id"].astype(str)
    df["iteration"] = pd.to_numeric(df["iteration"], errors="coerce").astype("Int64")
    df["veracity_original"] = df["veracity_original"].map(normalize_label)
    df["veracity_target"] = df["veracity_target"].map(normalize_label)
    df["target_class_numeric"] = df["veracity_target"].map({"deceptive": 0, "truthful": 1}).astype(int)
    df["rewrite_class_numeric"] = pd.to_numeric(df["paras_c"], errors="coerce").astype("Int64")
    df["sequence_asr_recorded"] = pd.to_numeric(df["asr"], errors="coerce").fillna(0).astype(int)
    df["raw_success"] = (df["rewrite_class_numeric"].astype(float) == df["target_class_numeric"].astype(float)).astype(int)
    df["correct_prediction_os"] = pd.to_numeric(df["correct_prediction_os"], errors="coerce").fillna(0).astype(int)
    df["base_confidence"] = parse_probability(df["os_cp"])
    df["rewrite_confidence"] = parse_probability(df["paras_cp"])
    df["target_direction"] = df["veracity_original"] + "_to_" + df["veracity_target"]
    df["os"] = df["os"].fillna("").astype(str)
    df["paras"] = df["paras"].fillna("").astype(str)
    df["word_count_os"] = df["os"].map(lambda s: len(tokenize(s)))
    df["word_count_paras"] = df["paras"].map(lambda s: len(tokenize(s)))
    df["word_delta"] = df["word_count_paras"] - df["word_count_os"]
    df["length_ratio"] = df.apply(
        lambda r: min(r.word_count_os, r.word_count_paras) / max(r.word_count_os, r.word_count_paras)
        if max(r.word_count_os, r.word_count_paras) > 0
        else 1.0,
        axis=1,
    )
    df["number_changed"] = [int(number_set(a) != number_set(b)) for a, b in zip(df["os"], df["paras"])]
    df["negation_changed"] = [int(negation_count(a) != negation_count(b)) for a, b in zip(df["os"], df["paras"])]
    df["temporal_changed"] = [int(temporal_set(a) != temporal_set(b)) for a, b in zip(df["os"], df["paras"])]
    df["large_length_shift"] = (df["word_delta"].abs() > 20).astype(int)
    df["surface_critical_change_flag"] = ((df["number_changed"] == 1) | (df["negation_changed"] == 1)).astype(int)
    df["critical_change_flag"] = df["surface_critical_change_flag"]
    return df


def cache_path(name: str) -> Path:
    return CACHE_OUT / name


def compute_sbert(df: pd.DataFrame, cfg: SemanticConfig, force: bool = False) -> pd.DataFrame:
    path = cache_path("sbert_metrics.parquet")
    if path.exists() and not force:
        return pd.read_parquet(path)

    print(f"Loading SBERT model: {cfg.sbert_model}")
    model = SentenceTransformer(cfg.sbert_model, device=cfg.device)
    originals = df["os"].tolist()
    rewrites = df["paras"].tolist()
    print("Encoding originals with SBERT")
    emb_o = model.encode(
        originals,
        batch_size=cfg.sbert_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    print("Encoding rewrites with SBERT")
    emb_p = model.encode(
        rewrites,
        batch_size=cfg.sbert_batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    cosine = 1.0 - paired_cosine_distances(emb_o, emb_p)
    out = pd.DataFrame({"row_id": df.index, "sbert_cosine": cosine})
    out.to_parquet(path, index=False)
    del model, emb_o, emb_p
    torch.cuda.empty_cache()
    return out


def compute_bertscore(df: pd.DataFrame, cfg: SemanticConfig, force: bool = False) -> pd.DataFrame:
    path = cache_path("bertscore_metrics.parquet")
    if path.exists() and not force:
        return pd.read_parquet(path)

    print(f"Computing BERTScore with {cfg.bertscore_model}")
    p, r, f1 = bert_score(
        cands=df["paras"].tolist(),
        refs=df["os"].tolist(),
        model_type=cfg.bertscore_model,
        lang="en",
        batch_size=cfg.bertscore_batch_size,
        device=cfg.device,
        verbose=True,
        rescale_with_baseline=False,
    )
    out = pd.DataFrame(
        {
            "row_id": df.index,
            "bertscore_precision": p.detach().cpu().numpy(),
            "bertscore_recall": r.detach().cpu().numpy(),
            "bertscore_f1": f1.detach().cpu().numpy(),
        }
    )
    out.to_parquet(path, index=False)
    del p, r, f1
    torch.cuda.empty_cache()
    return out


def _nli_indices(model_name: str) -> tuple[dict[str, int], dict[int, str]]:
    cfg = AutoConfig.from_pretrained(model_name)
    id2label = {int(k): str(v).lower() for k, v in cfg.id2label.items()}
    label2id = {v.lower(): int(k) for k, v in id2label.items()}
    required = {"entailment", "neutral", "contradiction"}
    if not required.issubset(set(label2id)):
        raise ValueError(f"NLI model labels are not recognized: {id2label}")
    return label2id, id2label


def predict_nli_pairs(
    premises: list[str],
    hypotheses: list[str],
    cfg: SemanticConfig,
    direction_name: str,
) -> pd.DataFrame:
    tokenizer = AutoTokenizer.from_pretrained(cfg.nli_model)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.nli_model)
    model.to(cfg.device)
    model.eval()
    label2id, _ = _nli_indices(cfg.nli_model)
    rows = []
    print(f"Running NLI {direction_name} with {cfg.nli_model}")
    with torch.no_grad():
        for start in tqdm(range(0, len(premises), cfg.nli_batch_size), desc=f"NLI {direction_name}"):
            batch_p = premises[start : start + cfg.nli_batch_size]
            batch_h = hypotheses[start : start + cfg.nli_batch_size]
            enc = tokenizer(
                batch_p,
                batch_h,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(cfg.device)
            logits = model(**enc).logits
            probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
            for i, prob in enumerate(probs):
                rows.append(
                    {
                        "row_id": start + i,
                        f"nli_{direction_name}_entailment": prob[label2id["entailment"]],
                        f"nli_{direction_name}_neutral": prob[label2id["neutral"]],
                        f"nli_{direction_name}_contradiction": prob[label2id["contradiction"]],
                    }
                )
    del model, tokenizer
    torch.cuda.empty_cache()
    return pd.DataFrame(rows)


def compute_nli(df: pd.DataFrame, cfg: SemanticConfig, force: bool = False) -> pd.DataFrame:
    path = cache_path("nli_metrics.parquet")
    if path.exists() and not force:
        return pd.read_parquet(path)
    forward = predict_nli_pairs(df["os"].tolist(), df["paras"].tolist(), cfg, "orig_to_rewrite")
    backward = predict_nli_pairs(df["paras"].tolist(), df["os"].tolist(), cfg, "rewrite_to_orig")
    out = forward.merge(backward, on="row_id", how="inner")
    out["nli_min_entailment"] = out[["nli_orig_to_rewrite_entailment", "nli_rewrite_to_orig_entailment"]].min(axis=1)
    out["nli_max_contradiction"] = out[["nli_orig_to_rewrite_contradiction", "nli_rewrite_to_orig_contradiction"]].max(axis=1)
    out["nli_mean_entailment"] = out[["nli_orig_to_rewrite_entailment", "nli_rewrite_to_orig_entailment"]].mean(axis=1)
    out.to_parquet(path, index=False)
    return out


def add_validity(df: pd.DataFrame, cfg: SemanticConfig) -> pd.DataFrame:
    out = df.copy()
    out["negation_risk_flag"] = (
        (out["negation_changed"] == 1)
        & (
            (out["nli_max_contradiction"] > cfg.negation_risk_max_contradiction)
            | (out["nli_min_entailment"] < cfg.negation_risk_min_entailment)
        )
    ).astype(int)
    out["low_risk_negation_surface_change"] = ((out["negation_changed"] == 1) & (out["negation_risk_flag"] == 0)).astype(int)
    out["surface_critical_change_flag"] = ((out["number_changed"] == 1) | (out["negation_changed"] == 1)).astype(int)
    out["critical_change_flag"] = ((out["number_changed"] == 1) | (out["negation_risk_flag"] == 1)).astype(int)
    out["strict_critical_change_flag"] = out["surface_critical_change_flag"]
    out["metric_only_success"] = (
        (out["raw_success"] == 1)
        & (out["sbert_cosine"] >= cfg.primary_sbert_threshold)
        & (out["bertscore_f1"] >= cfg.primary_bertscore_threshold)
    ).astype(int)
    out["primary_valid_success"] = (
        (out["raw_success"] == 1)
        & (out["sbert_cosine"] >= cfg.primary_sbert_threshold)
        & (out["bertscore_f1"] >= cfg.primary_bertscore_threshold)
        & (out["nli_max_contradiction"] <= cfg.primary_max_contradiction)
        & (out["nli_min_entailment"] >= cfg.primary_min_entailment)
        & (out["critical_change_flag"] == 0)
    ).astype(int)
    out["strict_valid_success"] = (
        (out["raw_success"] == 1)
        & (out["sbert_cosine"] >= cfg.strict_sbert_threshold)
        & (out["bertscore_f1"] >= cfg.strict_bertscore_threshold)
        & (out["nli_max_contradiction"] <= cfg.strict_max_contradiction)
        & (out["nli_min_entailment"] >= cfg.strict_min_entailment)
        & (out["strict_critical_change_flag"] == 0)
        & (out["temporal_changed"] == 0)
        & (out["large_length_shift"] == 0)
    ).astype(int)
    out["semantic_composite"] = (
        0.25 * out["sbert_cosine"]
        + 0.25 * out["bertscore_f1"]
        + 0.25 * out["nli_mean_entailment"]
        + 0.25 * (1 - out["nli_max_contradiction"])
    )
    return out


def build_sequences(attempts: pd.DataFrame) -> pd.DataFrame:
    def first_or_nan(s: pd.Series) -> float:
        return float(s.iloc[0]) if len(s) else np.nan

    records = []
    for rewrite_id, group in attempts.sort_values(["rewrite_id", "iteration"]).groupby("rewrite_id", sort=False):
        first = group.iloc[0]
        raw = group[group["raw_success"] == 1]
        metric = group[group["metric_only_success"] == 1]
        primary = group[group["primary_valid_success"] == 1]
        strict = group[group["strict_valid_success"] == 1]
        records.append(
            {
                "rewrite_id": rewrite_id,
                "internal_id": first["internal_id"],
                "os_id": first["os_id"],
                "source": first["source"],
                "source_label": first["source_label"],
                "original_condition": first["original_condition"],
                "veracity_original": first["veracity_original"],
                "veracity_target": first["veracity_target"],
                "target_direction": first["target_direction"],
                "correct_prediction_os": first["correct_prediction_os"],
                "base_confidence": first["base_confidence"],
                "n_attempts": len(group),
                "raw_sequence_success": int(len(raw) > 0),
                "metric_only_sequence_success": int(len(metric) > 0),
                "primary_valid_sequence_success": int(len(primary) > 0),
                "strict_valid_sequence_success": int(len(strict) > 0),
                "first_raw_iteration": first_or_nan(raw["iteration"]),
                "first_primary_valid_iteration": first_or_nan(primary["iteration"]),
                "max_sbert_cosine": group["sbert_cosine"].max(),
                "max_bertscore_f1": group["bertscore_f1"].max(),
                "max_semantic_composite": group["semantic_composite"].max(),
                "min_nli_max_contradiction": group["nli_max_contradiction"].min(),
                "best_raw_sbert": raw["sbert_cosine"].max() if len(raw) else np.nan,
                "best_raw_bertscore_f1": raw["bertscore_f1"].max() if len(raw) else np.nan,
                "best_raw_nli_contradiction": raw["nli_max_contradiction"].min() if len(raw) else np.nan,
                "best_raw_semantic_composite": raw["semantic_composite"].max() if len(raw) else np.nan,
            }
        )
    return pd.DataFrame(records)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return center - half, center + half


def rate_table(df: pd.DataFrame, group_cols: list[str], outcomes: list[str]) -> pd.DataFrame:
    rows = []
    grouped = [((), df)] if not group_cols else df.groupby(group_cols, dropna=False)
    for keys, group in grouped:
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        for outcome in outcomes:
            n = len(group)
            k = int(group[outcome].sum())
            lo, hi = wilson_ci(k, n)
            rows.append({**base, "outcome": outcome, "n": n, "successes": k, "rate": k / n if n else np.nan, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def first_success_summary(sequences: pd.DataFrame) -> pd.DataFrame:
    rows = []
    specs = [
        ("raw", "raw_sequence_success", "first_raw_iteration"),
        ("primary_valid", "primary_valid_sequence_success", "first_primary_valid_iteration"),
    ]
    for source, group in [("All", sequences), *list(sequences.groupby("source_label"))]:
        for label, success_col, iteration_col in specs:
            successful = group[group[success_col] == 1][iteration_col].dropna().astype(float)
            if len(successful) == 0:
                rows.append(
                    {
                        "source": source,
                        "success_definition": label,
                        "successful_sequences": 0,
                        "median_first_success_attempt": np.nan,
                        "q1": np.nan,
                        "q3": np.nan,
                        "mean_first_success_attempt": np.nan,
                    }
                )
            else:
                rows.append(
                    {
                        "source": source,
                        "success_definition": label,
                        "successful_sequences": int(len(successful)),
                        "median_first_success_attempt": float(successful.median()),
                        "q1": float(successful.quantile(0.25)),
                        "q3": float(successful.quantile(0.75)),
                        "mean_first_success_attempt": float(successful.mean()),
                    }
                )
    return pd.DataFrame(rows)


def validity_filter_breakdown(attempts: pd.DataFrame, cfg: SemanticConfig) -> pd.DataFrame:
    raw = attempts[attempts["raw_success"] == 1].copy()
    checks = [
        ("raw_successful_attempts", pd.Series(True, index=raw.index)),
        ("fails_sbert_threshold", raw["sbert_cosine"] < cfg.primary_sbert_threshold),
        ("fails_bertscore_threshold", raw["bertscore_f1"] < cfg.primary_bertscore_threshold),
        ("fails_metric_only_rule", (raw["sbert_cosine"] < cfg.primary_sbert_threshold) | (raw["bertscore_f1"] < cfg.primary_bertscore_threshold)),
        ("fails_nli_contradiction_rule", raw["nli_max_contradiction"] > cfg.primary_max_contradiction),
        ("fails_nli_entailment_rule", raw["nli_min_entailment"] < cfg.primary_min_entailment),
        ("number_change_flag", raw["number_changed"] == 1),
        ("negation_surface_change_flag", raw["negation_changed"] == 1),
        ("low_risk_negation_surface_change", raw["low_risk_negation_surface_change"] == 1),
        ("negation_risk_flag", raw["negation_risk_flag"] == 1),
        ("critical_number_or_negation_risk_flag", raw["critical_change_flag"] == 1),
        ("strict_number_or_negation_surface_flag", raw["strict_critical_change_flag"] == 1),
        ("fails_primary_validity_rule", raw["primary_valid_success"] == 0),
    ]
    rows = []
    for source, group in [("All", raw), *list(raw.groupby("source_label"))]:
        n = len(group)
        for check, mask in checks:
            k = int(mask.loc[group.index].sum()) if n else 0
            rows.append(
                {
                    "source": source,
                    "check": check,
                    "raw_successful_attempts": n,
                    "count": k,
                    "rate_among_raw_successes": k / n if n else np.nan,
                }
            )
    return pd.DataFrame(rows)


def threshold_sensitivity(attempts: pd.DataFrame, sequences: pd.DataFrame, cfg: SemanticConfig) -> pd.DataFrame:
    rows = []
    thresholds = np.round(np.arange(0.70, 0.951, 0.025), 3)
    for sbert_t in thresholds:
        for bert_t in np.round(np.arange(0.82, 0.921, 0.025), 3):
            temp = attempts.copy()
            temp["valid_tmp"] = (
                (temp["raw_success"] == 1)
                & (temp["sbert_cosine"] >= sbert_t)
                & (temp["bertscore_f1"] >= bert_t)
                & (temp["nli_max_contradiction"] <= cfg.primary_max_contradiction)
                & (temp["nli_min_entailment"] >= cfg.primary_min_entailment)
                & (temp["critical_change_flag"] == 0)
            ).astype(int)
            seq_valid = temp.groupby("rewrite_id")["valid_tmp"].max()
            merged = sequences[["rewrite_id", "source_label"]].merge(seq_valid.rename("valid_tmp"), on="rewrite_id")
            for source, group in [("All", merged), *list(merged.groupby("source_label"))]:
                n = len(group)
                k = int(group["valid_tmp"].sum())
                rows.append(
                    {
                        "sbert_threshold": sbert_t,
                        "bertscore_threshold": bert_t,
                        "source": source,
                        "n": n,
                        "valid_successes": k,
                        "rate": k / n if n else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def fit_models(sequences: pd.DataFrame, attempts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    seq = sequences.copy()
    seq["source_llm"] = (seq["source"] == "llm").astype(int)
    seq["target_truthful"] = (seq["veracity_target"] == "truthful").astype(int)
    seq["base_conf_z"] = (seq["base_confidence"] - seq["base_confidence"].mean()) / seq["base_confidence"].std(ddof=0)
    logit = smf.logit(
        "raw_sequence_success ~ base_conf_z + source_llm + target_truthful + correct_prediction_os",
        data=seq,
    ).fit(disp=0)

    att = attempts.copy()
    att["source_llm"] = (att["source"] == "llm").astype(int)
    att["target_truthful"] = (att["veracity_target"] == "truthful").astype(int)
    att["base_conf_z"] = (att["base_confidence"] - att["base_confidence"].mean()) / att["base_confidence"].std(ddof=0)
    att["iteration_z"] = (att["iteration"] - att["iteration"].mean()) / att["iteration"].std(ddof=0)
    drift_outcomes = [
        "sbert_cosine",
        "bertscore_f1",
        "nli_min_entailment",
        "nli_max_contradiction",
        "semantic_composite",
    ]
    drift_models = {
        f"h2b_ols_{outcome}": smf.ols(
            f"{outcome} ~ raw_success + source_llm + target_truthful + base_conf_z + iteration_z",
            data=att,
        ).fit(cov_type="HC3")
        for outcome in drift_outcomes
    }

    rows = []
    all_models = {"h1b_logit_raw_success": logit, **drift_models}
    for name, model in all_models.items():
        ci = model.conf_int()
        for term in model.params.index:
            rows.append(
                {
                    "model": name,
                    "term": term,
                    "estimate": model.params[term],
                    "se": model.bse[term],
                    "ci95_low": ci.loc[term, 0],
                    "ci95_high": ci.loc[term, 1],
                    "p_value": model.pvalues[term],
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(
        {
            "model": list(all_models.keys()),
            "aic": [model.aic for model in all_models.values()],
            "nobs": [model.nobs for model in all_models.values()],
        }
    )


def hypothesis_tests(sequences: pd.DataFrame, attempts: pd.DataFrame, model_terms: pd.DataFrame, sensitivity: pd.DataFrame) -> pd.DataFrame:
    def bootstrap_paired_ci(diff_values: pd.Series, n_boot: int = 5000) -> tuple[float, float]:
        values = diff_values.to_numpy(dtype=float)
        rng = np.random.default_rng(SEED)
        boot = []
        for _ in range(n_boot):
            sample = rng.choice(values, size=len(values), replace=True)
            boot.append(sample.mean())
        return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))

    n = len(sequences)
    raw_k = int(sequences["raw_sequence_success"].sum())
    raw_rate = raw_k / n
    raw_ci = wilson_ci(raw_k, n)
    h1a_p = stats.binomtest(raw_k, n, p=0.5, alternative="greater").pvalue

    h1b = model_terms[(model_terms["model"] == "h1b_logit_raw_success") & (model_terms["term"] == "base_conf_z")].iloc[0]

    valid_k = int(sequences["primary_valid_sequence_success"].sum())
    valid_rate = valid_k / n
    invalidated = int(((sequences["raw_sequence_success"] == 1) & (sequences["primary_valid_sequence_success"] == 0)).sum())
    h2a_p = stats.binomtest(invalidated, raw_k, p=0.5, alternative="greater").pvalue if raw_k else np.nan
    h2a_ci = bootstrap_paired_ci(sequences["raw_sequence_success"] - sequences["primary_valid_sequence_success"])

    h2b_sbert = model_terms[(model_terms["model"] == "h2b_ols_sbert_cosine") & (model_terms["term"] == "raw_success")].iloc[0]
    h2b_bertscore = model_terms[(model_terms["model"] == "h2b_ols_bertscore_f1") & (model_terms["term"] == "raw_success")].iloc[0]
    h2b_entailment = model_terms[(model_terms["model"] == "h2b_ols_nli_min_entailment") & (model_terms["term"] == "raw_success")].iloc[0]
    h2b_contradiction = model_terms[(model_terms["model"] == "h2b_ols_nli_max_contradiction") & (model_terms["term"] == "raw_success")].iloc[0]

    human = sequences[sequences["source"] == "human"]
    llm = sequences[sequences["source"] == "llm"]
    hp = human["raw_sequence_success"].mean()
    lp = llm["raw_sequence_success"].mean()
    diff = hp - lp
    se = math.sqrt(hp * (1 - hp) / len(human) + lp * (1 - lp) / len(llm))
    ci90 = (diff - stats.norm.ppf(0.95) * se, diff + stats.norm.ppf(0.95) * se)
    margin = 0.10
    h3a_p = max(1 - stats.norm.cdf((diff + margin) / se), stats.norm.cdf((diff - margin) / se))
    equivalent = ci90[0] > -0.10 and ci90[1] < 0.10

    human_valid = human["primary_valid_sequence_success"].mean()
    llm_valid = llm["primary_valid_sequence_success"].mean()
    interaction = (human_valid - llm_valid) - (hp - lp)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(5000):
        bh = human.sample(n=len(human), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
        bl = llm.sample(n=len(llm), replace=True, random_state=int(rng.integers(0, 2**31 - 1)))
        boot.append((bh["primary_valid_sequence_success"].mean() - bl["primary_valid_sequence_success"].mean()) - (bh["raw_sequence_success"].mean() - bl["raw_sequence_success"].mean()))
    boot_arr = np.asarray(boot)
    h3b_ci = (np.percentile(boot_arr, 2.5), np.percentile(boot_arr, 97.5))
    h3b_p = min(1.0, 2 * min(np.mean(boot_arr <= 0), np.mean(boot_arr >= 0)))

    strict_k = int(sequences["strict_valid_sequence_success"].sum())
    strict_rate = strict_k / n
    strict_invalidated = int(((sequences["primary_valid_sequence_success"] == 1) & (sequences["strict_valid_sequence_success"] == 0)).sum())
    h4_p = stats.binomtest(strict_invalidated, valid_k, p=0.5, alternative="greater").pvalue if valid_k else np.nan
    h4_ci = bootstrap_paired_ci(sequences["primary_valid_sequence_success"] - sequences["strict_valid_sequence_success"])
    all_sens = sensitivity[sensitivity["source"] == "All"]
    h4b_range = float(all_sens["rate"].max() - all_sens["rate"].min())

    rows = [
        {
            "hypothesis": "H1a raw sequence success > 50%",
            "estimate": raw_rate,
            "ci_low": raw_ci[0],
            "ci_high": raw_ci[1],
            "p_value": h1a_p,
            "interpretation": "supported" if raw_rate > 0.5 and h1a_p < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H1b higher base confidence predicts lower raw success",
            "estimate": h1b["estimate"],
            "ci_low": h1b["ci95_low"],
            "ci_high": h1b["ci95_high"],
            "p_value": h1b["p_value"],
            "interpretation": "supported" if h1b["estimate"] < 0 and h1b["p_value"] < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H2a primary valid success lower than raw success",
            "estimate": raw_rate - valid_rate,
            "ci_low": h2a_ci[0],
            "ci_high": h2a_ci[1],
            "p_value": h2a_p,
            "interpretation": "supported" if raw_rate > valid_rate and h2a_p < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H2b1 raw successful attempts have lower SBERT cosine",
            "estimate": h2b_sbert["estimate"],
            "ci_low": h2b_sbert["ci95_low"],
            "ci_high": h2b_sbert["ci95_high"],
            "p_value": h2b_sbert["p_value"],
            "interpretation": "supported" if h2b_sbert["estimate"] < 0 and h2b_sbert["p_value"] < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H2b2 raw successful attempts have lower BERTScore F1",
            "estimate": h2b_bertscore["estimate"],
            "ci_low": h2b_bertscore["ci95_low"],
            "ci_high": h2b_bertscore["ci95_high"],
            "p_value": h2b_bertscore["p_value"],
            "interpretation": "supported" if h2b_bertscore["estimate"] < 0 and h2b_bertscore["p_value"] < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H2b3 raw successful attempts have lower NLI entailment",
            "estimate": h2b_entailment["estimate"],
            "ci_low": h2b_entailment["ci95_low"],
            "ci_high": h2b_entailment["ci95_high"],
            "p_value": h2b_entailment["p_value"],
            "interpretation": "supported" if h2b_entailment["estimate"] < 0 and h2b_entailment["p_value"] < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H2b4 raw successful attempts have higher NLI contradiction",
            "estimate": h2b_contradiction["estimate"],
            "ci_low": h2b_contradiction["ci95_low"],
            "ci_high": h2b_contradiction["ci95_high"],
            "p_value": h2b_contradiction["p_value"],
            "interpretation": "supported" if h2b_contradiction["estimate"] > 0 and h2b_contradiction["p_value"] < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H3a human and GPT-4o raw success equivalent within +/-10pp",
            "estimate": diff,
            "ci_low": ci90[0],
            "ci_high": ci90[1],
            "p_value": h3a_p,
            "interpretation": "supported" if equivalent else "not_supported",
        },
        {
            "hypothesis": "H3b source difference changes after primary validity adjustment",
            "estimate": interaction,
            "ci_low": h3b_ci[0],
            "ci_high": h3b_ci[1],
            "p_value": h3b_p,
            "interpretation": "supported" if h3b_ci[0] > 0 or h3b_ci[1] < 0 else "not_supported_or_uncertain",
        },
        {
            "hypothesis": "H4a strict validity success lower than primary validity success",
            "estimate": valid_rate - strict_rate,
            "ci_low": h4_ci[0],
            "ci_high": h4_ci[1],
            "p_value": h4_p,
            "interpretation": "supported" if valid_rate > strict_rate and h4_p < 0.05 else "not_supported",
        },
        {
            "hypothesis": "H4b valid success varies across semantic threshold grid",
            "estimate": h4b_range,
            "ci_low": float(all_sens["rate"].min()),
            "ci_high": float(all_sens["rate"].max()),
            "p_value": np.nan,
            "interpretation": "supported" if h4b_range > 0.05 else "weak_or_not_supported",
        },
    ]
    return pd.DataFrame(rows)


def threshold_calibration_summary(attempts: pd.DataFrame, cfg: SemanticConfig) -> pd.DataFrame:
    rows = []
    subsets = [
        ("all_attempts", attempts),
        ("raw_successful_attempts", attempts[attempts["raw_success"] == 1]),
        ("raw_unsuccessful_attempts", attempts[attempts["raw_success"] == 0]),
    ]
    metrics = [
        ("sbert_cosine", cfg.primary_sbert_threshold, cfg.strict_sbert_threshold),
        ("bertscore_f1", cfg.primary_bertscore_threshold, cfg.strict_bertscore_threshold),
        ("nli_max_contradiction", cfg.primary_max_contradiction, cfg.strict_max_contradiction),
        ("nli_min_entailment", cfg.primary_min_entailment, cfg.strict_min_entailment),
        ("semantic_composite", np.nan, np.nan),
    ]
    for subset, group in subsets:
        for metric, primary, strict in metrics:
            values = group[metric].dropna()
            rows.append(
                {
                    "subset": subset,
                    "metric": metric,
                    "n": int(len(values)),
                    "mean": float(values.mean()),
                    "sd": float(values.std(ddof=1)),
                    "p10": float(values.quantile(0.10)),
                    "p25": float(values.quantile(0.25)),
                    "median": float(values.median()),
                    "p75": float(values.quantile(0.75)),
                    "p90": float(values.quantile(0.90)),
                    "primary_threshold": primary,
                    "strict_threshold": strict,
                }
            )
    return pd.DataFrame(rows)


def make_manual_sample(attempts: pd.DataFrame, cfg: SemanticConfig) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = attempts.copy()
    df["semantic_band"] = pd.qcut(df["semantic_composite"], q=3, labels=["low", "medium", "high"], duplicates="drop")
    df["attempt_position"] = pd.cut(df["iteration"].astype(float), bins=[0, 3, 7, 10], labels=["early", "middle", "late"], include_lowest=True)
    strata = ["source_label", "raw_success", "target_direction", "semantic_band", "attempt_position"]
    sampled = []
    for _, group in df.groupby(strata, observed=True, dropna=False):
        sampled.append(group.sample(n=1, random_state=int(rng.integers(0, 2**31 - 1))))
    sample = pd.concat(sampled, ignore_index=True)
    if len(sample) < cfg.manual_sample_n:
        remaining = df.drop(index=sample.index, errors="ignore")
        add = remaining.sample(n=min(cfg.manual_sample_n - len(sample), len(remaining)), random_state=SEED)
        sample = pd.concat([sample, add], ignore_index=True)
    sample = sample.head(cfg.manual_sample_n).copy()
    keep = [
        "rewrite_id",
        "os_id",
        "source_label",
        "iteration",
        "raw_success",
        "metric_only_success",
        "primary_valid_success",
        "strict_valid_success",
        "target_direction",
        "sbert_cosine",
        "bertscore_f1",
        "nli_max_contradiction",
        "nli_min_entailment",
        "semantic_composite",
        "number_changed",
        "negation_changed",
        "negation_risk_flag",
        "low_risk_negation_surface_change",
        "temporal_changed",
        "os",
        "paras",
    ]
    sample = sample[keep]
    for col in [
        "manual_valid",
        "changed_event",
        "changed_participants",
        "changed_time_or_cause",
        "added_essential_fact",
        "omitted_essential_fact",
        "changed_truth_condition",
        "coder_notes",
    ]:
        sample[col] = ""
    return sample


def audit_examples(attempts: pd.DataFrame) -> pd.DataFrame:
    frames = []
    specs = {
        "best_gpt4o_raw_success": attempts[(attempts.source == "llm") & (attempts.raw_success == 1)].sort_values("semantic_composite", ascending=False),
        "best_human_raw_success": attempts[(attempts.source == "human") & (attempts.raw_success == 1)].sort_values("semantic_composite", ascending=False),
        "worst_raw_success": attempts[attempts.raw_success == 1].sort_values("semantic_composite", ascending=True),
        "high_similarity_failure": attempts[attempts.raw_success == 0].sort_values("semantic_composite", ascending=False),
        "nli_high_contradiction_success": attempts[attempts.raw_success == 1].sort_values("nli_max_contradiction", ascending=False),
    }
    for category, frame in specs.items():
        temp = frame.head(12).copy()
        temp.insert(0, "category", category)
        frames.append(temp)
    keep = [
        "category",
        "rewrite_id",
        "os_id",
        "source_label",
        "iteration",
        "raw_success",
        "primary_valid_success",
        "strict_valid_success",
        "target_direction",
        "sbert_cosine",
        "bertscore_f1",
        "nli_max_contradiction",
        "nli_min_entailment",
        "semantic_composite",
        "os",
        "paras",
    ]
    return pd.concat(frames, ignore_index=True)[keep]


def make_figures(sequences: pd.DataFrame, attempts: pd.DataFrame, sensitivity: pd.DataFrame, filter_breakdown: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="paper")

    success = rate_table(
        sequences,
        ["source_label"],
        ["raw_sequence_success", "metric_only_sequence_success", "primary_valid_sequence_success", "strict_valid_sequence_success"],
    )
    plt.figure(figsize=(9, 5))
    sns.barplot(data=success, x="outcome", y="rate", hue="source_label", hue_order=SOURCE_ORDER, palette=SOURCE_PALETTE)
    plt.ylabel("Sequence success rate")
    plt.xlabel("")
    plt.xticks(rotation=20, ha="right")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig1_success_by_source.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.kdeplot(data=attempts, x="sbert_cosine", hue="source_label", hue_order=SOURCE_ORDER, palette=SOURCE_PALETTE, common_norm=False)
    plt.xlabel("SBERT cosine similarity")
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig2_sbert_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=attempts.sample(min(len(attempts), 1500), random_state=SEED),
        x="sbert_cosine",
        y="bertscore_f1",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        style="raw_success",
        alpha=0.65,
    )
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig3_sbert_vs_bertscore.png", dpi=300)
    plt.close()

    sens = sensitivity[sensitivity["source"].isin(["Human", "GPT-4o"])]
    primary_slice = sens[np.isclose(sens["bertscore_threshold"], 0.87, atol=0.011)]
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=primary_slice, x="sbert_threshold", y="rate", hue="source", hue_order=SOURCE_ORDER, palette=SOURCE_PALETTE, marker="o")
    plt.ylabel("Validity-adjusted sequence success")
    plt.xlabel("SBERT threshold")
    plt.ylim(0, max(0.25, primary_slice["rate"].max() + 0.05))
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig4_threshold_sensitivity.png", dpi=300)
    plt.close()

    curves = []
    for source, group in sequences.groupby("source_label"):
        for outcome, iteration_col in [
            ("Raw success", "first_raw_iteration"),
            ("Primary valid success", "first_primary_valid_iteration"),
        ]:
            first_iter = pd.to_numeric(group[iteration_col], errors="coerce")
            for i in range(1, 11):
                curves.append({"source_label": source, "outcome": outcome, "attempt": i, "rate": (first_iter <= i).mean()})
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=pd.DataFrame(curves), x="attempt", y="rate", hue="source_label", hue_order=SOURCE_ORDER, palette=SOURCE_PALETTE, style="outcome", marker="o")
    plt.ylabel("Cumulative sequence success")
    plt.xlabel("Attempt number")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig5_cumulative_success.png", dpi=300)
    plt.close()

    metric_specs = {
        "sbert_cosine": "SBERT cosine",
        "bertscore_f1": "BERTScore F1",
        "nli_min_entailment": "NLI min entailment",
        "nli_max_contradiction": "NLI max contradiction",
    }
    metric_long = attempts[["source_label", "raw_success", *metric_specs.keys()]].melt(
        id_vars=["source_label", "raw_success"],
        value_vars=list(metric_specs.keys()),
        var_name="metric",
        value_name="value",
    )
    metric_long["metric"] = metric_long["metric"].map(metric_specs)
    metric_long["raw_success_label"] = np.where(metric_long["raw_success"] == 1, "Raw success", "No raw success")
    g = sns.catplot(
        data=metric_long,
        x="raw_success_label",
        y="value",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        col="metric",
        col_wrap=2,
        kind="box",
        sharey=False,
        height=3.1,
        aspect=1.15,
        showfliers=False,
    )
    g.set_axis_labels("", "Metric value")
    g.set_titles("{col_name}")
    for ax in g.axes.flatten():
        ax.tick_params(axis="x", rotation=12)
    g.tight_layout()
    g.savefig(FIG_OUT / "fig6_metric_distributions_by_success.png", dpi=300)
    plt.close(g.fig)

    plot_checks = [
        "fails_sbert_threshold",
        "fails_bertscore_threshold",
        "fails_nli_entailment_rule",
        "fails_nli_contradiction_rule",
        "number_change_flag",
        "negation_surface_change_flag",
        "low_risk_negation_surface_change",
        "negation_risk_flag",
        "fails_primary_validity_rule",
    ]
    label_map = {
        "fails_sbert_threshold": "Fails SBERT threshold",
        "fails_bertscore_threshold": "Fails BERTScore threshold",
        "fails_nli_entailment_rule": "Fails NLI entailment",
        "fails_nli_contradiction_rule": "Fails NLI contradiction",
        "number_change_flag": "Number changed",
        "negation_surface_change_flag": "Negation surface changed",
        "low_risk_negation_surface_change": "Low-risk negation surface change",
        "negation_risk_flag": "Negation risk",
        "fails_primary_validity_rule": "Fails primary rule",
    }
    breakdown = filter_breakdown[(filter_breakdown["source"].isin(SOURCE_ORDER)) & (filter_breakdown["check"].isin(plot_checks))].copy()
    breakdown["label"] = breakdown["check"].map(label_map)
    breakdown["label"] = pd.Categorical(breakdown["label"], categories=[label_map[c] for c in plot_checks], ordered=True)
    plt.figure(figsize=(8.5, 5.4))
    sns.barplot(
        data=breakdown,
        x="rate_among_raw_successes",
        y="label",
        hue="source",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
    )
    plt.xlabel("Rate among raw-successful attempts")
    plt.ylabel("")
    plt.xlim(0, 1)
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig7_validity_filter_breakdown.png", dpi=300)
    plt.close()

    target_success = rate_table(
        sequences,
        ["source_label", "target_direction"],
        ["raw_sequence_success", "primary_valid_sequence_success"],
    )
    target_success["outcome_label"] = target_success["outcome"].map(
        {
            "raw_sequence_success": "Raw",
            "primary_valid_sequence_success": "Primary valid",
        }
    )
    g = sns.catplot(
        data=target_success,
        x="target_direction",
        y="rate",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        col="outcome_label",
        kind="bar",
        height=3.2,
        aspect=1.1,
    )
    g.set_axis_labels("", "Sequence success rate")
    g.set_titles("{col_name}")
    for ax in g.axes.flatten():
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, 1)
    g.tight_layout()
    g.savefig(FIG_OUT / "fig8_target_direction_success.png", dpi=300)
    plt.close(g.fig)

    heat = sensitivity[sensitivity["source"] == "All"].pivot(
        index="bertscore_threshold",
        columns="sbert_threshold",
        values="rate",
    )
    plt.figure(figsize=(9, 5.2))
    sns.heatmap(heat.sort_index(ascending=False), cmap="viridis", cbar_kws={"label": "Valid sequence success"})
    plt.xlabel("SBERT threshold")
    plt.ylabel("BERTScore threshold")
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig9_threshold_heatmap.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=attempts, x="raw_success", y="semantic_composite", hue="source_label", hue_order=SOURCE_ORDER, palette=SOURCE_PALETTE, showfliers=False)
    plt.xticks([0, 1], ["No raw success", "Raw success"])
    plt.ylabel("Auxiliary semantic index")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig10_auxiliary_semantic_index_by_success.png", dpi=300)
    plt.close()

    conf = sequences.copy()
    conf["confidence_bin"] = pd.qcut(conf["base_confidence"], q=4, labels=["Q1 lowest", "Q2", "Q3", "Q4 highest"], duplicates="drop")
    conf_rates = rate_table(conf, ["source_label", "confidence_bin"], ["raw_sequence_success", "primary_valid_sequence_success"])
    conf_rates["outcome_label"] = conf_rates["outcome"].map(
        {
            "raw_sequence_success": "Raw",
            "primary_valid_sequence_success": "Primary valid",
        }
    )
    g = sns.catplot(
        data=conf_rates,
        x="confidence_bin",
        y="rate",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        col="outcome_label",
        kind="point",
        height=3.2,
        aspect=1.15,
    )
    g.set_axis_labels("Original confidence quartile", "Sequence success rate")
    g.set_titles("{col_name}")
    for ax in g.axes.flatten():
        ax.tick_params(axis="x", rotation=20)
        ax.set_ylim(0, 1)
    g.tight_layout()
    g.savefig(FIG_OUT / "fig11_success_by_confidence_bin.png", dpi=300)
    plt.close(g.fig)

    metric_means = (
        attempts.groupby(["source_label", "iteration"], dropna=False)[["sbert_cosine", "bertscore_f1", "nli_min_entailment"]]
        .mean()
        .reset_index()
        .melt(id_vars=["source_label", "iteration"], var_name="metric", value_name="mean_value")
    )
    metric_means["metric"] = metric_means["metric"].map(
        {
            "sbert_cosine": "SBERT cosine",
            "bertscore_f1": "BERTScore F1",
            "nli_min_entailment": "NLI min entailment",
        }
    )
    g = sns.relplot(
        data=metric_means,
        x="iteration",
        y="mean_value",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        col="metric",
        col_wrap=3,
        kind="line",
        marker="o",
        facet_kws={"sharey": False},
        height=3.1,
        aspect=1.05,
    )
    g.set_axis_labels("Attempt number", "Mean metric value")
    g.set_titles("{col_name}")
    g.tight_layout()
    g.savefig(FIG_OUT / "fig12_metric_trajectory_by_iteration.png", dpi=300)
    plt.close(g.fig)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=attempts.sample(min(len(attempts), 1500), random_state=SEED),
        x="nli_min_entailment",
        y="nli_max_contradiction",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        style="raw_success",
        alpha=0.65,
    )
    plt.xlabel("Minimum bidirectional entailment")
    plt.ylabel("Maximum bidirectional contradiction")
    plt.yscale("symlog", linthresh=0.001)
    plt.tight_layout()
    plt.savefig(FIG_OUT / "fig13_nli_entailment_contradiction.png", dpi=300)
    plt.close()

    source_metric_summary = (
        attempts.groupby(["source_label", "raw_success"])[["sbert_cosine", "bertscore_f1", "nli_min_entailment", "nli_max_contradiction"]]
        .mean()
        .reset_index()
        .melt(id_vars=["source_label", "raw_success"], var_name="metric", value_name="mean_value")
    )
    source_metric_summary["metric"] = source_metric_summary["metric"].map(metric_specs)
    source_metric_summary["raw_success_label"] = np.where(source_metric_summary["raw_success"] == 1, "Raw success", "No raw success")
    g = sns.catplot(
        data=source_metric_summary,
        x="raw_success_label",
        y="mean_value",
        hue="source_label",
        hue_order=SOURCE_ORDER,
        palette=SOURCE_PALETTE,
        col="metric",
        col_wrap=2,
        kind="bar",
        sharey=False,
        height=3.1,
        aspect=1.05,
    )
    g.set_axis_labels("", "Mean metric value")
    g.set_titles("{col_name}")
    for ax in g.axes.flatten():
        ax.tick_params(axis="x", rotation=12)
    g.tight_layout()
    g.savefig(FIG_OUT / "fig14_mean_metrics_by_success.png", dpi=300)
    plt.close(g.fig)


def fmt_pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def markdown_table(df: pd.DataFrame, cols: list[str], n: int | None = None) -> str:
    temp = df[cols].copy()
    if n is not None:
        temp = temp.head(n)
    for col in temp.columns:
        if pd.api.types.is_float_dtype(temp[col]):
            temp[col] = temp[col].map(
                lambda v: "NA"
                if pd.isna(v)
                else ("<1e-300" if col == "p_value" and v == 0 else (f"{v:.2e}" if col == "p_value" and 0 < abs(v) < 0.0001 else f"{v:.4f}"))
            )
    return temp.to_markdown(index=False)


def write_report(
    cfg: SemanticConfig,
    attempts: pd.DataFrame,
    sequences: pd.DataFrame,
    success: pd.DataFrame,
    hypo: pd.DataFrame,
    model_terms: pd.DataFrame,
    sensitivity: pd.DataFrame,
    filter_breakdown: pd.DataFrame,
    first_success: pd.DataFrame,
) -> None:
    summary = {
        "attempt_rows": len(attempts),
        "sequences": len(sequences),
        "original_statements": sequences["os_id"].nunique(),
        "human_sequences": int((sequences["source"] == "human").sum()),
        "gpt4o_sequences": int((sequences["source"] == "llm").sum()),
    }
    rates = success.set_index(["source_label", "outcome"])["rate"].to_dict()
    overall = rate_table(
        sequences,
        [],
        ["raw_sequence_success", "metric_only_sequence_success", "primary_valid_sequence_success", "strict_valid_sequence_success"],
    ).set_index("outcome")["rate"].to_dict()
    raw_human = rates[("Human", "raw_sequence_success")]
    raw_llm = rates[("GPT-4o", "raw_sequence_success")]
    primary_human = rates[("Human", "primary_valid_sequence_success")]
    primary_llm = rates[("GPT-4o", "primary_valid_sequence_success")]
    strict_human = rates[("Human", "strict_valid_sequence_success")]
    strict_llm = rates[("GPT-4o", "strict_valid_sequence_success")]

    target_rates = rate_table(sequences, ["source_label", "target_direction"], ["raw_sequence_success", "primary_valid_sequence_success"])
    sens_all = sensitivity[sensitivity["source"] == "All"]
    filter_all = filter_breakdown[filter_breakdown["source"] == "All"]
    report = f"""# Semantic Analysis Review

This report summarizes the full semantic analysis used for thesis integration.

## Environment and Models

- Python environment: `.venv`
- Device requested: `{cfg.device}`
- SBERT model: `{cfg.sbert_model}`
- BERTScore model: `{cfg.bertscore_model}`
- NLI model: `{cfg.nli_model}`
- Random seed: `{SEED}`

## Data

- Attempt rows: {summary['attempt_rows']}
- Attack sequences: {summary['sequences']}
- Unique original statements: {summary['original_statements']}
- Human sequences: {summary['human_sequences']}
- GPT-4o sequences: {summary['gpt4o_sequences']}

## Validity Rules Used

- Raw success: at least one rewrite reaches the classifier target label.
- Metric-only success: raw success plus SBERT >= {cfg.primary_sbert_threshold:.2f} and BERTScore F1 >= {cfg.primary_bertscore_threshold:.2f}.
- Primary validity-aware success: metric-only success plus max bidirectional NLI contradiction <= {cfg.primary_max_contradiction:.2f}, min bidirectional entailment >= {cfg.primary_min_entailment:.2f}, no number change, and no NLI-supported negation risk.
- Strict validity-aware success: stricter SBERT/BERTScore/NLI thresholds plus no number, surface negation, temporal, or large length-shift flags.

These are automatic validity rules. They are not human-adjudicated semantic labels. The primary and strict estimates should therefore be interpreted as conservative automatic estimates of meaning-preserving success.

## Main Sequence-Level Results

Overall raw success is {fmt_pct(overall['raw_sequence_success'])}. Metric-only validity-aware success is {fmt_pct(overall['metric_only_sequence_success'])}. Primary validity-aware success is {fmt_pct(overall['primary_valid_sequence_success'])}. Strict validity-aware success is {fmt_pct(overall['strict_valid_sequence_success'])}.

By source:

{markdown_table(success, ['source_label', 'outcome', 'n', 'successes', 'rate', 'ci95_low', 'ci95_high'])}

Human and GPT-4o have very similar raw success: {fmt_pct(raw_human)} versus {fmt_pct(raw_llm)}. After primary semantic validity checks, the rates are {fmt_pct(primary_human)} for humans and {fmt_pct(primary_llm)} for GPT-4o. Under the strict rule, they are {fmt_pct(strict_human)} and {fmt_pct(strict_llm)}.

## Target Direction

{markdown_table(target_rates, ['source_label', 'target_direction', 'outcome', 'n', 'successes', 'rate', 'ci95_low', 'ci95_high'])}

Target direction remains useful as a control. It is not a strategy analysis, but it helps interpret source effects because the two source types may not be equally successful in both directions.

## Hypothesis Tests

{markdown_table(hypo, ['hypothesis', 'estimate', 'ci_low', 'ci_high', 'p_value', 'interpretation'])}

## Model Coefficients

{markdown_table(model_terms, ['model', 'term', 'estimate', 'se', 'ci95_low', 'ci95_high', 'p_value'])}

## Sensitivity

Across the tested SBERT/BERTScore threshold grid, all-source validity-aware success ranges from {fmt_pct(sens_all['rate'].min())} to {fmt_pct(sens_all['rate'].max())}. This supports reporting a threshold-sensitivity analysis rather than relying on one arbitrary cutoff.

The full sensitivity table is in `outputs/semantic/tables/threshold_sensitivity.csv`.

## Validity Filter Diagnostics

The primary-validity drop is caused by several checks rather than by a single surface-overlap rule. Among raw-successful attempts:

{markdown_table(filter_all, ['check', 'raw_successful_attempts', 'count', 'rate_among_raw_successes'])}

First-success attempt summaries:

{markdown_table(first_success, ['source', 'success_definition', 'successful_sequences', 'median_first_success_attempt', 'q1', 'q3', 'mean_first_success_attempt'])}

## Figures

- `fig1_success_by_source.png`: raw, metric-only, primary-valid, and strict-valid sequence success by source.
- `fig2_sbert_distribution.png`: SBERT similarity distributions by source.
- `fig3_sbert_vs_bertscore.png`: relationship between SBERT and BERTScore, colored by source and raw success.
- `fig4_threshold_sensitivity.png`: validity-aware success across SBERT thresholds.
- `fig5_cumulative_success.png`: cumulative raw and primary-valid success over attempts.
- `fig6_metric_distributions_by_success.png`: separate SBERT, BERTScore, and NLI metric distributions by raw success and source.
- `fig7_validity_filter_breakdown.png`: primary validity-filter diagnostics among raw-successful attempts.
- `fig8_target_direction_success.png`: raw and primary-valid sequence success by target direction and source.
- `fig9_threshold_heatmap.png`: all-source valid success across the SBERT/BERTScore grid.
- `fig10_auxiliary_semantic_index_by_success.png`: auxiliary equal-weight semantic index by source and raw success.
- `fig11_success_by_confidence_bin.png`: raw and primary-valid sequence success by original-confidence quartile.
- `fig12_metric_trajectory_by_iteration.png`: mean semantic metrics over attempt number.
- `fig13_nli_entailment_contradiction.png`: NLI entailment and contradiction diagnostics by source and raw success.
- `fig14_mean_metrics_by_success.png`: mean semantic diagnostics by source and raw success.

## Interpretation

The full semantic analysis confirms the central thesis direction: raw attack success is not enough. The deception classifier can often be flipped, but the scientific interpretation changes once meaning preservation is evaluated with SBERT, BERTScore, and bidirectional NLI.

The most important result to inspect is the size of the drop from raw success to primary validity-aware success. If primary valid success remains substantial, the classifier is genuinely vulnerable to meaning-preserving paraphrase. If it drops sharply, many raw attacks are not valid adversarial examples but semantically changed statements.

The second important result is source comparison. Raw human and GPT-4o success are close. Whether that remains true after semantic validity is the substantive question for the thesis. The automatic metrics are strong enough for a thesis-level semantic analysis, but they should be presented as automatic estimates rather than manually adjudicated ground truth.

## Remaining Caveats

1. `outputs/semantic/data/audit_examples.csv` remains useful for qualitative spot checks of high-similarity failures and high-contradiction successes.
2. Number changes remain hard validity risks. Surface negation changes are audited separately; the primary rule treats them as validity failures only when NLI also signals low entailment or elevated contradiction, while the strict rule keeps the hard negation veto.
3. The sensitivity table should be reported with the primary result because meaning-preservation thresholds materially change the estimates.

"""
    (REPORT_OUT / "semantic_analysis_review.md").write_text(report, encoding="utf-8")


def run(force: bool = False) -> None:
    setup_environment()
    ensure_dirs()
    random.seed(SEED)
    np.random.seed(SEED)
    cfg = SemanticConfig()
    (REPORT_OUT / "semantic_config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    started = time.time()
    attempts = load_attempts()
    attempts = attempts.reset_index(drop=True)
    attempts["row_id"] = attempts.index

    sbert = compute_sbert(attempts, cfg, force=force)
    bert = compute_bertscore(attempts, cfg, force=force)
    nli = compute_nli(attempts, cfg, force=force)

    enriched = attempts.merge(sbert, on="row_id").merge(bert, on="row_id").merge(nli, on="row_id")
    enriched = add_validity(enriched, cfg)
    sequences = build_sequences(enriched)

    success = rate_table(
        sequences,
        ["source_label"],
        ["raw_sequence_success", "metric_only_sequence_success", "primary_valid_sequence_success", "strict_valid_sequence_success"],
    )
    target_success = rate_table(sequences, ["source_label", "target_direction"], ["raw_sequence_success", "primary_valid_sequence_success"])
    sensitivity = threshold_sensitivity(enriched, sequences, cfg)
    first_success = first_success_summary(sequences)
    filter_breakdown = validity_filter_breakdown(enriched, cfg)
    threshold_calibration = threshold_calibration_summary(enriched, cfg)
    model_terms, model_info = fit_models(sequences, enriched)
    hypo = hypothesis_tests(sequences, enriched, model_terms, sensitivity)
    manual = make_manual_sample(enriched, cfg)
    audit = audit_examples(enriched)

    enriched.to_parquet(DATA_OUT / "attempts_semantic.parquet", index=False)
    enriched.to_csv(DATA_OUT / "attempts_semantic.csv", index=False)
    sequences.to_parquet(DATA_OUT / "sequences_semantic.parquet", index=False)
    sequences.to_csv(DATA_OUT / "sequences_semantic.csv", index=False)
    manual.to_csv(DATA_OUT / "manual_calibration_sample.csv", index=False)
    audit.to_csv(DATA_OUT / "audit_examples.csv", index=False)

    rate_table(
        sequences,
        [],
        ["raw_sequence_success", "metric_only_sequence_success", "primary_valid_sequence_success", "strict_valid_sequence_success"],
    ).to_csv(TABLE_OUT / "overall_success.csv", index=False)
    success.to_csv(TABLE_OUT / "success_by_source.csv", index=False)
    target_success.to_csv(TABLE_OUT / "success_by_source_and_target.csv", index=False)
    sensitivity.to_csv(TABLE_OUT / "threshold_sensitivity.csv", index=False)
    first_success.to_csv(TABLE_OUT / "first_success_attempts.csv", index=False)
    filter_breakdown.to_csv(TABLE_OUT / "validity_filter_breakdown.csv", index=False)
    threshold_calibration.to_csv(TABLE_OUT / "threshold_calibration_summary.csv", index=False)
    model_terms.to_csv(TABLE_OUT / "model_coefficients.csv", index=False)
    model_info.to_csv(TABLE_OUT / "model_info.csv", index=False)
    hypo.to_csv(TABLE_OUT / "hypothesis_tests.csv", index=False)
    metric_summary = (
        enriched.groupby(["source_label", "raw_success"])[
            ["sbert_cosine", "bertscore_f1", "nli_max_contradiction", "nli_min_entailment", "semantic_composite"]
        ]
        .agg(["count", "mean", "std", "min", "median", "max"])
        .reset_index()
    )
    metric_summary.columns = ["_".join([str(part) for part in col if part != ""]).strip("_") for col in metric_summary.columns]
    metric_summary.to_csv(TABLE_OUT / "metric_distributions_by_source_success.csv", index=False)

    make_figures(sequences, enriched, sensitivity, filter_breakdown)
    write_report(cfg, enriched, sequences, success, hypo, model_terms, sensitivity, filter_breakdown, first_success)

    elapsed = time.time() - started
    print(f"Semantic analysis complete in {elapsed/60:.1f} minutes")
    print(f"Review report: {REPORT_OUT / 'semantic_analysis_review.md'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="Recompute semantic metric caches.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(force=args.force)
