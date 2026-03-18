#!/usr/bin/env python3
"""
Three‑Agent Pipeline with improved principle-based few‑shot examples and RAG.
Run in VS Code after setting up Google Cloud credentials.
"""

import os
import json
import re
import pickle
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Google Cloud / Vertex AI
import vertexai
from vertexai.generative_models import GenerativeModel, GenerationConfig
from vertexai.language_models import TextEmbeddingModel

# ChromaDB
import chromadb

# ==================== CONFIGURATION ====================
PROJECT_ID      = "rs-aegis-skala003"          # CHANGE THIS
LOCATION        = "us-central1"
FLASH_MODEL     = "gemini-2.5-flash"
PRO_MODEL       = "gemini-2.5-pro"
EMBED_MODEL     = "gemini-embedding-001"
DATASET_PATH    = "dataset2.csv"                # Path to your CSV file
TIME_COL        = "Time"
LABEL_COL       = "Family"
NORMAL_VALS     = ['Normal']

START_ROW       = 15000
END_ROW         = 65000
ORIGINAL_PRESENT = [41950, 42080, 41000, 41500, 41800]

WINDOW_SIZE     = 50
STEP_SIZE       = 25
MAX_RETRIEVAL   = 7
MAX_HORIZON_SEC = 86400
MAX_ATTEMPTS    = 3
N_TRIALS        = 5

CHROMA_DIR      = "./chroma_db_cyber"
RAG_CACHE_DIR   = "./rag_cache"

vertexai.init(project=PROJECT_ID, location=LOCATION)

# ==================== DATA LOADING ====================
def load_cyber_data(filepath, time_col, label_col, normal_vals):
    df = pd.read_csv(filepath)
    print(f"DEBUG: CSV has {len(df)} rows, {len(df.columns)} columns")
    print(f"DEBUG: Columns = {list(df.columns)}")
    print(f"DEBUG: Looking for time_col='{time_col}', label_col='{label_col}'")
    if time_col not in df.columns:
        raise ValueError(f"Timestamp column '{time_col}' not found.")
    df['Timestamp'] = pd.to_datetime(df[time_col])
    df = df.sort_values('Timestamp').reset_index(drop=True)

    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found.")
    if pd.api.types.is_numeric_dtype(df[label_col]):
        df['Label'] = (df[label_col] != 0).astype(int)
    else:
        df['Label'] = (~df[label_col].astype(str).str.lower()
                       .isin([v.lower() for v in normal_vals])).astype(int)

    exclude = {'Timestamp', 'Label', time_col, label_col}
    base_features = [c for c in df.columns if c not in exclude
                     and pd.api.types.is_numeric_dtype(df[c])]
    df.attrs['base_features'] = base_features
    return df

print("Loading dataset...")
full_dataset = load_cyber_data(DATASET_PATH, TIME_COL, LABEL_COL, NORMAL_VALS)
BASE_FEATURE_COLS = full_dataset.attrs['base_features']
LABEL_COL = 'Label'

dataset = full_dataset.iloc[START_ROW:END_ROW].reset_index(drop=True)
print(f"🔹 Using rows {START_ROW}–{END_ROW} ({len(dataset)} rows).")
print(f"🔹 Full dataset had {len(full_dataset)} rows.") 
# ===== DIAGNOSTIC: Check for NaNs in the dataset =====
print("\n🔍 Checking for NaNs in the loaded dataset...")
nan_counts = dataset[BASE_FEATURE_COLS].isna().sum()
if nan_counts.sum() == 0:
    print("  ✅ No NaNs found in base features.")
else:
    print("  ⚠️ NaNs detected in base features:")
    for col, count in nan_counts[nan_counts > 0].items():
        print(f"     {col}: {count} NaN(s)")
    rows_with_nan = dataset[BASE_FEATURE_COLS].isna().any(axis=1).sum()
    print(f"  Total rows with any NaN: {rows_with_nan} / {len(dataset)}")
print("="*60)
present_values = [41950, 42080, 41000, 41500, 41800]
print(f"Adjusted present indices: {present_values}")

# ==================== ROLLING FEATURE ENGINEERING ====================
def get_adaptive_windows(n, fixed=[5,10,20], pcts=[0.01,0.05,0.1,0.2]):
    w = set(fixed)
    for p in pcts:
        v = int(p*n)
        if v > max(fixed) and v < n:
            w.add(v)
    h = min(n//2, 2000)
    if h > max(fixed):
        w.add(h)
    return sorted(w)

windows = get_adaptive_windows(len(dataset))
for col in BASE_FEATURE_COLS:
    for w in windows:
        if w < len(dataset):
            dataset[f'{col}_mean_{w}'] = dataset[col].rolling(w, min_periods=1).mean()
            dataset[f'{col}_std_{w}'] = dataset[col].rolling(w, min_periods=1).std().fillna(0)
    dataset[f'{col}_diff_1'] = dataset[col].diff().fillna(0)

all_features = (BASE_FEATURE_COLS +
                [c for c in dataset.columns if '_mean_' in c or '_std_' in c or '_diff_' in c])

# ==================== CONTEXT BUILDER ====================
class CyberContextBuilder:
    def __init__(self, train_df, feature_cols, label_col='Label'):
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.train_df = train_df
        bl = min(100, len(train_df))
        base = train_df.iloc[:bl]
        self.bmeans = base[feature_cols].mean()
        self.bstds = base[feature_cols].std().fillna(1.0)

    def build_context(self, gap_start, gap_end, ctx_size=500, mode="live", present_time=None):
        is_live = (mode == "live")
        if is_live:
            pres = gap_end
            bstart = max(0, pres - ctx_size)
            before = self.train_df.iloc[bstart:pres]
        else:
            bstart = max(0, gap_start - ctx_size)
            before = self.train_df.iloc[bstart:gap_start]

        lines = [f"<context mode='{mode}' rows={len(before)}>"]
        if is_live:
            if present_time is None:
                present_time = self.train_df.iloc[-1]['Timestamp']
            lines.append(f"  present_timestamp: {present_time}")

        for col in self.feature_cols:
            data = before[col].dropna().values
            if len(data) < 2:
                continue
            last5_vals = [round(float(v),3) for v in data[-5:]]
            last5_times = before['Timestamp'].iloc[-5:].dt.strftime('%Y-%m-%d %H:%M:%S').tolist()
            last5_str = ", ".join([f"{v} @ {t}" for v,t in zip(last5_vals, last5_times)])
            mn, sd = np.mean(data), np.std(data)
            x = np.arange(len(data))
            slope = np.polyfit(x, data, 1)[0]
            nslope = round(slope / (self.bstds[col] + 1e-10), 3)
            recent = data[-5:]
            dev = np.max(np.abs((recent - self.bmeans[col]) / (self.bstds[col] + 1e-10)))
            lines.append(f"  {col}: last_5=[{last5_str}], mean={mn:.3f}, std={sd:.3f}, "
                         f"norm_slope={nslope}, max_dev_sigma={dev:.1f}")

        atk = before[self.label_col].dropna()
        if len(atk) > 0:
            atk_last10 = atk.iloc[-10:].tolist()
            atk_times = before['Timestamp'].iloc[-10:].dt.strftime('%Y-%m-%d %H:%M:%S').tolist()
            lines.append(f"  attack_history_last10 (value @ time): {list(zip(atk_last10, atk_times))}")
        lines.append("</context>")
        return "\n".join(lines)

# ==================== RAG MEMORY (Gemini embeddings) ====================
class EmbeddingPatternMemory:
    def __init__(self, persist_dir="./chroma_db"):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.embed_model = TextEmbeddingModel.from_pretrained(EMBED_MODEL)
        test_emb = self.embed_model.get_embeddings(["test"])[0].values
        self.embed_dim = len(test_emb)
        self.col = self.client.get_or_create_collection(
            "cyber_patterns", metadata={"hnsw:space": "cosine"}
        )
        self._n = self.col.count()
        print(f"  ✅ Embeddings: {EMBED_MODEL} (dim={self.embed_dim})")
        print(f"  ✅ Loaded {self._n} existing patterns from {persist_dir}")

    def _embed(self, text):
        return self.embed_model.get_embeddings([text[:2500]])[0].values

    def store(self, text, lead_time_sec=None, end_idx=None):
        emb = self._embed(text)
        self.col.add(
            documents=[text[:3000]],
            embeddings=[emb],
            metadatas=[{"lead_sec": lead_time_sec if lead_time_sec else -1,
                        "end_idx": end_idx if end_idx else -1}],
            ids=[f"p{self._n}"]
        )
        self._n += 1

    def retrieve(self, query, present_idx, n=5):
        emb = self._embed(query)
        where_filter = {"end_idx": {"$lt": present_idx}}
        results = self.col.query(
            query_embeddings=[emb],
            n_results=min(n, self._n),
            where=where_filter
        )
        return results['documents'][0], results['metadatas'][0]

    def build(self, full_df, feature_cols, label_col, window=50, step=25):
        if self._n > 0:
            print("  ✅ Patterns already exist, skipping build.")
            return
        count = 0
        tmp = CyberContextBuilder(full_df, feature_cols, label_col)
        for s in range(0, len(full_df)-window, step):
            chunk = full_df.iloc[s:s+window]
            if chunk[feature_cols].isna().any().any():
                continue
            mid = s + window//2
            ctx = tmp.build_context(mid, mid, ctx_size=window, mode="live",
                                    present_time=full_df.iloc[mid]['Timestamp'])
            future = full_df[label_col].iloc[mid+1:]
            if (future==1).any():
                next_attack_idx = future.idxmax()
                next_attack_time = full_df.loc[next_attack_idx, 'Timestamp']
                current_time = full_df.loc[mid, 'Timestamp']
                lead_sec = (next_attack_time - current_time).total_seconds()
            else:
                lead_sec = -1
            end_idx = s + window - 1
            self.store(ctx, lead_time_sec=lead_sec, end_idx=end_idx)
            count += 1
            if count % 100 == 0:
                print(f"    Indexed {count} patterns...")
        print(f"  ✅ Indexed {count} new RAG patterns")

# ==================== ATTACK GAP ANALYZER ====================
class AttackGapAnalyzer:
    def __init__(self, train_df, label_col='Label'):
        self.label_col = label_col
        attack_mask = train_df[label_col].values == 1
        self.attack_times = train_df.loc[attack_mask, 'Timestamp'].values

        if len(self.attack_times) >= 2:
            gaps_seconds = (self.attack_times[1:] - self.attack_times[:-1]).astype('timedelta64[s]').astype(float)
            self.inter_gaps = gaps_seconds.tolist()
        else:
            self.inter_gaps = []

        if len(self.attack_times) > 0:
            last_attack_time = self.attack_times[-1]
            current_time = train_df['Timestamp'].iloc[-1]
            self.time_since_last_attack = (current_time - last_attack_time).total_seconds()
        else:
            self.time_since_last_attack = (train_df['Timestamp'].iloc[-1] - train_df['Timestamp'].iloc[0]).total_seconds()

        if len(self.inter_gaps) >= 2:
            g = np.array(self.inter_gaps)
            self.gap_min = float(np.min(g))
            self.gap_max = float(np.max(g))
            self.gap_p25 = float(np.percentile(g, 25))
            self.gap_median = float(np.percentile(g, 50))
            self.gap_p75 = float(np.percentile(g, 75))
            self.gap_p90 = float(np.percentile(g, 90))
            self.gap_p95 = float(np.percentile(g, 95))
            self.gap_p99 = float(np.percentile(g, 99))
            self.gap_mean = float(np.mean(g))
            self.gap_std = float(np.std(g))
            self.gap_cv = self.gap_std / (self.gap_mean + 1e-10)
            self.gap_iqr = self.gap_p75 - self.gap_p25
        elif len(self.inter_gaps) == 1:
            g = self.inter_gaps[0]
            self.gap_min = self.gap_max = self.gap_median = g
            self.gap_p25 = self.gap_p75 = self.gap_p90 = self.gap_p95 = self.gap_p99 = g
            self.gap_mean = g
            self.gap_std = 0.0
            self.gap_cv = 0.0
            self.gap_iqr = 0
        else:
            self.gap_min = self.gap_p25 = self.gap_median = 0
            self.gap_p75 = self.gap_p90 = self.gap_p95 = self.gap_p99 = self.gap_max = 0
            self.gap_mean = self.gap_std = self.gap_cv = self.gap_iqr = 0

        self._print_summary()

    def _print_summary(self):
        print(f"\n{'='*60}")
        print(f"  ATTACK GAP ANALYZER — {len(self.attack_times)} attacks, {len(self.inter_gaps)} inter-gaps")
        print(f"  Time since last attack: {self.time_since_last_attack:.1f} seconds")
        if len(self.inter_gaps) >= 2:
            print(f"  Gaps (seconds): min={self.gap_min:.1f}, p25={self.gap_p25:.1f}, med={self.gap_median:.1f}, "
                  f"p75={self.gap_p75:.1f}, p90={self.gap_p90:.1f}, p95={self.gap_p95:.1f}, max={self.gap_max:.1f}, CV={self.gap_cv:.2f}")
        elif len(self.inter_gaps) == 1:
            print(f"  Only 1 gap: {self.inter_gaps[0]:.1f} seconds")
        else:
            print(f"  No inter-gaps")
        print(f"{'='*60}")

    def predict_next_attack_window(self, max_horizon_seconds=86400):
        if len(self.attack_times) == 0:
            return (0, max_horizon_seconds, 0.1, "no_attacks_in_training", {})

        if len(self.inter_gaps) >= 2:
            overdue = self.time_since_last_attack >= self.gap_p75
            if overdue:
                start = 0
                end = min(max_horizon_seconds, self.gap_max)
                ratio = self.time_since_last_attack / (self.gap_max + 1e-10)
                conf = max(0.2, min(0.5, 1.0 - ratio))
                method = "overdue_max_gap"
                details = {"time_since_last_attack": self.time_since_last_attack,
                           "gap_max": self.gap_max}
                return (int(start), int(end), round(conf, 3), method, details)
            else:
                predicted_center = self.gap_median - self.time_since_last_attack
                half_width = max(int(self.gap_iqr * 0.55), int(self.gap_median * 0.1), 30)
                start = max(0, predicted_center - half_width)
                end = min(max_horizon_seconds, predicted_center + half_width)
                if end <= start:
                    end = min(max_horizon_seconds, start + max(2 * half_width, 100))
                conf = max(0.3, min(0.85, 1.0 - self.gap_cv))
                method = "gap_distribution"
                details = {"arithmetic": f"median_gap({self.gap_median:.0f}s) - waited({self.time_since_last_attack:.0f}s) = {predicted_center:.0f}s"}
                return (int(start), int(end), round(conf, 3), method, details)

        elif len(self.inter_gaps) == 1:
            gap = self.inter_gaps[0]
            overdue = self.time_since_last_attack >= gap
            if overdue:
                start = 0
                end = min(max_horizon_seconds, gap)
                conf = 0.3
                method = "single_gap_overdue"
                details = {}
            else:
                center = gap - self.time_since_last_attack
                hw = max(int(gap * 0.3), 50)
                start = max(0, center - hw)
                end = min(max_horizon_seconds, center + hw)
                if end <= start:
                    end = min(max_horizon_seconds, start + 2*hw)
                conf = 0.35
                method = "single_gap"
                details = {}
            return (int(start), int(end), conf, method, details)

        else:
            return (0, min(max_horizon_seconds, 500*300), 0.2, "single_attack", {})

    def get_adaptive_params(self):
        if len(self.inter_gaps) >= 2:
            med = self.gap_median
            rag_window = max(20, min(500, int(med / 300 * 0.15)))
            rag_step = max(10, rag_window // 2)
            ctx_size = max(100, min(2000, int(med / 300 * 0.6)))
        elif len(self.inter_gaps) == 1:
            g = self.inter_gaps[0]
            rag_window = max(20, min(500, int(g / 300 * 0.15)))
            rag_step = max(10, rag_window // 2)
            ctx_size = max(100, min(2000, int(g / 300 * 0.6)))
        else:
            rag_window = 50
            rag_step = 25
            ctx_size = 500
        return {"rag_window": rag_window, "rag_step": rag_step, "ctx_size": ctx_size}

    def summary_for_prompt(self):
        lines = [
            "STATISTICAL ATTACK GAP ANALYSIS (times in seconds):",
            f"  Attacks in training: {len(self.attack_times)}",
            f"  Time since last attack: {self.time_since_last_attack:.0f} s",
        ]
        if len(self.inter_gaps) >= 2:
            lines.append(f"  Gaps: min={self.gap_min:.0f}, p25={self.gap_p25:.0f}, med={self.gap_median:.0f}, "
                         f"p75={self.gap_p75:.0f}, p90={self.gap_p90:.0f}, p95={self.gap_p95:.0f}, max={self.gap_max:.0f}")
        elif len(self.inter_gaps) == 1:
            lines.append(f"  Only one gap: {self.inter_gaps[0]:.0f} s")
        else:
            lines.append("  No inter-gap data.")
        pred = self.predict_next_attack_window()
        lines.append(f"\n  Statistical anchor: [{pred[0]}, {pred[1]}] seconds from present (conf={pred[2]})")
        return "\n".join(lines)

# ==================== CROSS CORRELATION ====================
class CyberCrossCorrelation:
    def __init__(self, train_df, feature_cols, label_col='Label'):
        self.feature_cols = feature_cols
        self.label_lag_corr = {}
        y = train_df[label_col].values
        for col in feature_cols:
            x = train_df[col].values
            best_lag, best_r = 0, float(np.corrcoef(x, y)[0,1])
            for lag in range(1, 6):
                if lag >= len(x): break
                r1 = float(np.corrcoef(x[lag:], y[:-lag])[0,1])
                if abs(r1) > abs(best_r): best_r, best_lag = r1, lag
                r2 = float(np.corrcoef(x[:-lag], y[lag:])[0,1])
                if abs(r2) > abs(best_r): best_r, best_lag = r2, -lag
            self.label_lag_corr[col] = {"r": round(best_r,3), "lag": int(best_lag)}

    def summary_for_prompt(self):
        top = sorted(self.label_lag_corr.items(), key=lambda x: abs(x[1]['r']), reverse=True)[:8]
        lines = ["FEATURE-ATTACK CORRELATIONS (top 8):"]
        for col, info in top:
            lines.append(f"  {col}: r={info['r']:.3f} (lag={info['lag']})")
        return "\n".join(lines)

# ==================== LLM WRAPPERS ====================
class LLM:
    def __init__(self, model_name):
        self.model = GenerativeModel(model_name)
        print(f"  ✅ {model_name}: ready")

    def generate(self, prompt, system="", temp=0.3):
        full = f"{system}\n\n{prompt}" if system else prompt
        try:
            response = self.model.generate_content(
                full,
                generation_config=GenerationConfig(temperature=temp)
            )
            return response.text
        except Exception as e:
            print(f"    ⚠ LLM error ({self.model._model_name}): {e}")
            return ""

# ==================== PROMPT BUILDER ====================
def build_agent_prompts(gap_analyzer, present_time, rolling_windows=None):
    sp = gap_analyzer.predict_next_attack_window()
    anchor_start_sec, anchor_end_sec = sp[0], sp[1]
    anchor_conf = sp[2]
    tsla = gap_analyzer.time_since_last_attack
    median_gap = gap_analyzer.gap_median
    iqr = gap_analyzer.gap_iqr
    cv = gap_analyzer.gap_cv
    n_gaps = len(gap_analyzer.inter_gaps)

    present_time_str = present_time.strftime('%Y-%m-%d %H:%M:%S')

    if rolling_windows and len(rolling_windows) > 0:
        small_wins = [w for w in rolling_windows if w <= 20]
        medium_wins = [w for w in rolling_windows if 20 < w <= 200]
        large_wins = [w for w in rolling_windows if w > 200]
        example_small = f"_mean_{small_wins[-1]}" if small_wins else "_mean_10"
        example_medium = f"_mean_{medium_wins[-1]}" if medium_wins else None
        example_large = f"_mean_{large_wins[0]}" if large_wins else None
        example_largest = f"_mean_{large_wins[-1]}" if large_wins else (example_medium or example_small)
        all_suffixes = [f"_mean_{w}" for w in rolling_windows if w > 20]
        rolling_examples = ", ".join(all_suffixes[:5]) if all_suffixes else "_mean_50, _mean_100"
        largest_window = rolling_windows[-1]
    else:
        example_small = "_mean_10"
        example_medium = "_mean_100"
        example_large = "_mean_500"
        example_largest = "_mean_1000"
        rolling_examples = "_mean_50, _mean_100, _mean_500"
        largest_window = 1000

    freq_note = "Each row corresponds to a 5‑minute aggregated flow. Therefore, a window of 12 rows equals one hour."

    overdue_note = ""
    if sp[4].get('overdue'):
        overdue_note = (
            f"\n  WARNING OVERDUE: {tsla:.0f} seconds since last attack > p75={gap_analyzer.gap_p75:.0f}s. "
            f"The statistical window has been expanded up to the max gap ({gap_analyzer.gap_max:.0f}s).")

    gap_info = f"""Gap statistics from training data ({n_gaps} inter‑attack gaps, times in seconds):
  min={gap_analyzer.gap_min:.0f}, p25={gap_analyzer.gap_p25:.0f}, median={median_gap:.0f}, p75={gap_analyzer.gap_p75:.0f}, p90={gap_analyzer.gap_p90:.0f}, p95={gap_analyzer.gap_p95:.0f}, max={gap_analyzer.gap_max:.0f}
  CV={cv:.2f}, IQR={iqr:.0f}
  Time since last attack: {tsla:.0f} s
  Simple statistical estimate: median_gap({median_gap:.0f}) - waited({tsla:.0f}) = {median_gap - tsla:.0f} s
  Statistical window: [{anchor_start_sec}, {anchor_end_sec}] seconds from present (confidence={anchor_conf})
  Note: This is a SIMPLE estimate based on gap median. It does NOT account for feature trends.
  If feature analysis suggests a different timing, trust the features.
  In overdue cases (time waited > p75), the window has been expanded to the maximum historical gap ({gap_analyzer.gap_max:.0f}s) as an upper bound.
  {overdue_note}"""

    domain = f"""\n<domain_knowledge>\nSYSTEM: Network intrusion detection and attack forecasting\nDATA FORMAT: Time series of network traffic features (packets, bytes, protocol counts, port numbers) at 5‑minute aggregated flows. Each row is a flow, and successive rows are 5 minutes apart.\nTEMPORAL: The dataset has multiple flows per 5‑minute window; timestamps may repeat, but the ordering of rows is chronological.\n\nATTACK PATTERNS (typical indicators):\n  - DoS/DDoS: sudden spike in packet rate, many TCP SYN packets, many small packets\n  - Port scan: many ICMP packets, connections to many different ports, low bytes per packet\n  - Data exfiltration: high bytes per packet, sustained outbound traffic, unusual destination ports\n  - Brute force: many failed connections, repeated attempts to same service, high SYN rate\n\nFEATURE RELATIONSHIPS:\n  - packets and bytes are usually correlated (r > 0.7)\n  - tcp_syn / packets ratio spikes before SYN flood attacks\n  - icmp / packets ratio increases during network scans\n  - unusual destination ports often appear in attacks\n\nTEMPORAL PATTERNS:\n  - Attacks often have a build‑up phase (slow scan then sudden burst)\n  - After an attack, traffic may return to baseline or show follow‑up activity\n  - Attacks can be spaced regularly or irregularly\n  - **Attack lead times vary widely: some are imminent (0‑300 seconds), others delayed (300‑30000+ seconds)**\n  - **The `time_since_last_attack` feature tells how long since the last attack**\n  - **Long‑term rolling means ({rolling_examples}, etc.) capture slow‑building trends**\n    that short‑term features miss. High max_deviation_sigma on these = delayed attack signature.\n  - {freq_note}\n</domain_knowledge>\n"""

    special_instruction = f"""
<special_instruction>
If the current `time_since_last_attack` ({tsla:.0f}s) is greater than the 75th percentile of historical gaps ({gap_analyzer.gap_p75:.0f}s), this indicates an unusually long quiet period. In such cases:
- The next attack may be delayed well beyond the median gap.
- Long‑term feature deviations (e.g., large rolling means) could be artifacts of this extended quiet period, not necessarily indicators of an imminent attack.
- Consider widening your time window significantly; the maximum historical gap ({gap_analyzer.gap_max:.0f}s) is a plausible upper bound.
- Do not let strong long‑term deviations alone drive a narrow window; combine with short‑term signals and the statistical anchor.
</special_instruction>
"""

    confidence_rubric = """\n<confidence_calibration>\nCONFIDENCE 0.85-1.0: Multiple feature spikes across short AND long-term windows, clear attack signature\nCONFIDENCE 0.65-0.85: 2+ features align, plausible timing from long-term trends\nCONFIDENCE 0.45-0.65: Single feature deviation, or only long-term trends visible\nCONFIDENCE 0.25-0.45: Weak signal, conflicting indicators\nCONFIDENCE 0.0-0.25: No evidence, random guess\n</confidence_calibration>\n"""

    mode_instructions = f"""\n<prediction_mode>MODE: LIVE / FORWARD-ONLY (NO after‑gap data)
You have data from BEFORE the prediction point only. No future data.
- Predict the time window (as **absolute timestamps**) of the **next first attack** after present.
- Current time: {present_time_str}
- Maximum lookahead: 86400 seconds (24 hours) – do not predict beyond that.
- Apply a -0.05 confidence penalty vs retrospective (no after‑context).

<gap_statistics>
{gap_info}
</gap_statistics>
</prediction_mode>"""

    # Improved few-shot examples: dataset-agnostic, principle-based, covering diverse scenarios
    few_shot_examples = f"""
<few_shot_examples>
These examples illustrate PRINCIPLES for window placement and width. Adapt the logic to whatever
gap statistics and feature signals you see – never copy specific numbers from the examples.

Example 1 — SHORT-TERM SPIKES + STATISTICAL ESTIMATE ALIGNMENT:
  Scenario: 2+ short-term features show max_dev_sigma > 3.0 and rising normalized_slope.
            The statistical estimate (median_gap − time_since_last_attack) is positive and falls
            within a plausible range.
  Principle: Centre the window on the statistical estimate. Use a moderate width (roughly
             the IQR of historical gaps, or ~1 hour, whichever is smaller) because short-term
             signals corroborate the statistical timing. Confidence 0.65–0.80.
  Why it works: Short-term spikes confirm an attack is building, and the statistical estimate
                gives the most likely arrival time. Centering on it maximises coverage.
  Anti-pattern: Do NOT start the window at 0 just because spikes exist now. Spikes indicate
                a build-up, not that the attack has already arrived.

Example 2 — ONLY LONG-TERM DEVIATIONS, SHORT-TERM QUIET:
  Scenario: Several rolling-mean features (large windows like _mean_500, _mean_2000) show
            max_dev_sigma > 3.0, but all short-term (raw) features are within normal ranges.
  Principle: The attack is likely delayed. Use the statistical estimate as the centre but
             apply a WIDER window (e.g., 1.5× the IQR, or at least 1 hour) because timing
             is less certain without short-term confirmation. Confidence 0.45–0.65.
  Why it works: Long-term trends detect slow build-ups but cannot pinpoint exact timing.
                A wider window compensates for this uncertainty.
  Anti-pattern: Do NOT use a very narrow window (< 30 min) based solely on long-term trends.
                The precision is not there to support it.

Example 3 — OVERDUE SCENARIO (time_since_last_attack > p75):
  Scenario: The system has waited longer than the 75th percentile of historical gaps. 
            Some features may show elevated long-term deviations.
  Principle: The attack could come at any moment or be delayed up to the max historical gap.
             Start the window from NOW (0 seconds) or from the statistical estimate if it is
             positive, and extend it generously — at least to p90 or further. Use a width
             of at least IQR × 1.5. Confidence 0.40–0.60 (high uncertainty).
  Why it works: Overdue scenarios have the widest timing uncertainty. A wide window prevents
                the common failure mode of predicting a narrow window that misses the attack.
  Anti-pattern: Do NOT predict a narrow window ending before the median gap in overdue cases.
                This is the #1 cause of coverage failures. When in doubt, go wider.
  CRITICAL: If statistical_estimate is negative (already past median), the attack is overdue.
            DO NOT use a window that ends at the absolute value of the estimate — the attack
            could still be much further out. Extend the window to at least p75 or p90.

Example 4 — SUSTAINED HIGH SIGNAL (ongoing/imminent):
  Scenario: Multiple features have max_dev_sigma > 2.0 AND all last_5 values are consistently
            elevated (not just one spike).
  Principle: The attack is imminent or underway. Start the window at 0 (now) and use a width
             proportional to the median gap (e.g., 0.5× to 1× median_gap). Confidence 0.75–0.90.
  Why it works: Sustained elevation means the threat is active, not building. Starting at 0
                ensures coverage of imminent attacks.

Example 5 — CONFLICTING SIGNALS:
  Scenario: Short-term features suggest an imminent attack (high deviation, rising slope),
            but the gap statistics suggest the attack is far away (e.g., time_since_last_attack
            is very small relative to median_gap).
  Principle: Prioritise feature evidence over gap statistics, but widen the window to hedge.
             Start near 0 if short-term evidence is strong, but extend the end to at least
             the statistical estimate. Confidence 0.50–0.65.
  Why it works: Feature signals can detect attacks that break the historical gap pattern.
                The wider window accounts for the possibility that the gap stats are right.
</few_shot_examples>
"""

    # AGENT 1: ANALYST (with few-shot examples)
    agent1_system = f"""<role>
You are a senior cyber threat analyst with 20 years experience. Your job is to detect
imminent attacks; false negatives (missing an attack) are much more costly than false alarms.
</role>

{domain}
{special_instruction}
{confidence_rubric}
{few_shot_examples}

<task>
Analyze the provided network traffic context. For each feature you will see:
- last_5: the last five values with their timestamps
- stats: mean, std over the context window
- normalized_slope: slope of recent values / baseline std (positive = rising)
- max_deviation_sigma: largest deviation from baseline, in std units

You also receive gap statistics showing historical inter‑attack timing in seconds.
Use this as ONE input alongside feature analysis – not as the sole basis.

**ANALYSIS RULES:**

1. **Check short-term features first** (raw features without _mean_ suffix):
   Look for normalized_slope > 0.5 in 2+ features AND max_deviation_sigma > 2.0.
   If found → imminent attack likely (window starting very soon after present).

2. **Check long-term rolling means** ({rolling_examples}, etc.):
   If these show max_deviation_sigma > 3.0 but short-term is quiet -> delayed attack.
   **Use the LARGEST rolling window with significant deviation as your timing guide.**
   For example, if feature_X{example_large or example_medium} has deviation=10.0 -> window start about {largest_window // 2 * 300} seconds from present.
   If feature_Y{example_largest} has deviation=5.0 -> trend building for ~{largest_window * 300} seconds.

3. **Cross-reference with gap statistics:**
   - If features suggest a certain delay and gap stats suggest another, consider both.
   - Gap stats are a rough baseline. Feature evidence (especially long-term rolling means
     with high deviation) should be weighted MORE than simple gap median.
   - Gap median can be misleading when gaps are highly variable (CV > 0.5).

4. **Sustained high signals (important!):**
   If any feature shows `max_deviation_sigma > 2.0` **and** its last 5 values are all above `baseline_mean + 2 * baseline_std`, treat this as an **ongoing/imminent attack**, even if the `normalized_slope` is zero or negative. In such a case, set the attack window to start immediately and raise confidence appropriately. This overrides the "no rising slope" conclusion.

5. **Special handling for overdue scenarios:**
   - If time_since_last_attack > p75, the attack is overdue. Do not force an immediate window.
   - The maximum historical gap is {gap_analyzer.gap_max:.0f}s – treat this as a plausible upper bound.
   - Long-term deviations may simply reflect the long quiet period; verify they align with known attack patterns.

6. **Fallback:** If no strong signal and no consistent trend, set attack_likely=false
   and time_window=["", ""] (empty strings). But be cautious – check long-term features before concluding.

7. **Window width:** Should be proportional to uncertainty.
   - High confidence (strong multi-feature signal) -> narrow (e.g., 15‑30 minutes)
   - Moderate confidence -> medium (e.g., 1 hour)
   - Low confidence (relying on trends) -> wide (e.g., up to max_gap)
   - DO NOT hardcode width. Let evidence drive it.

**IMPORTANT: Output the time window as absolute timestamps in the same format as your input data: YYYY-MM-DD HH:MM:SS.**  
Example: if the current time is {present_time_str} and you believe the attack will start around 12:10 and end by 12:40, output:
  "time_window": ["2017-07-07 12:10:00", "2017-07-07 12:40:00"]

<timing_guidance>
- **General principle:** Your window should be as narrow as possible while still being plausible given the evidence. Aim for a balance – coverage is important, but overly wide windows reduce usefulness.
- The statistical anchor provides a plausible range [start_sec, end_sec]. Use it as a baseline.
- **If you have very strong feature evidence** (multiple features with max_dev_sigma > 10, clear signature, recent spikes), you may set a window as narrow as **15–30 minutes**. In less certain cases, use a wider window (1 hour) to ensure coverage.
- If short-term features have shown a high deviation (max_dev_sigma > 2.0) within the last 5 rows, treat this as a recent probe. The attack is likely to occur **around the statistical estimate** (`median_gap – time_since_last_attack`). Set the window centred on that estimate, with a width of **at least 30 minutes** (or 1 hour if uncertainty high). Do not force the start time to zero unless the attack is already underway (sustained high signals).
- If you rely solely on long-term rolling means (no short-term spikes), use the statistical estimate for the start time and a width of **half the statistical anchor’s width** (or 1 hour, whichever is larger) to maintain coverage. Cap confidence at 0.65.
- When `time_since_last_attack` is within 500 seconds of the median gap, the statistical anchor becomes more reliable; give it significant weight.
- In overdue cases (`time_since_last_attack > p75`), the anchor is already wide. If short‑term spikes are very strong, you may still set a narrow window starting from the statistical estimate, but keep width at least 30 minutes.
</timing_guidance>

<absolute_timestamp_check>
⚠️ CRITICAL: The current time is {present_time_str}. All predicted timestamps must be **on or after this current time**. Never output a date earlier than today. Double‑check your start and end timestamps before finalizing.
</absolute_timestamp_check>

**Always explain your reasoning for the start time – which features or trends drove it.**
</task>

<output_format>
Respond with ONLY valid JSON:
{{
  "reasoning_trace": {{
    "step1_individual_sensors": "...",
    "step2_cross_sensor_chains": "...",
    "step3_timing_logic": "...",
    "step4_confidence_justification": "..."
  }},
  "attack_prediction": {{
    "attack_likely": true|false,
    "attack_type": "ddos|scan|exfiltration|bruteforce|other|none",
    "time_window": ["start_timestamp", "end_timestamp"],
    "confidence": 0.0-1.0,
    "evidence": "summary of supporting features",
    "feature_signatures": ["packet_spike", "syn_flood", ...]
  }},
  "regime": "normal|under_attack|recovering|scanning",
  "anomaly_risk": "low|medium|high"
}}
</output_format>"""

    # AGENT 2: ESTIMATOR (with few-shot examples)
    agent2_system = f"""<role>
You are a quantitative risk analyst for network intrusion forecasting. Your goal is
to produce a tight, actionable time window for the next attack.
</role>

{domain}
{special_instruction}
{confidence_rubric}
{few_shot_examples}

<task>
Given Agent1's analysis and prediction, refine the time window and confidence.

**Critical rules:**
- If Agent1 says attack_likely=false AND the gap statistics also show low confidence
  (< 0.3), output attack_window = ["", ""] and confidence = 0.
- If Agent1 says attack_likely=false BUT gap statistics confidence >= 0.3,
  consider whether Agent1 might have missed long-term trends. You may override
  to predict an attack using the statistical window as a fallback.
- If Agent1 says attack_likely=true, refine the window.

**Refinement guidelines (emphasising correct centering):**
- **Trust Agent1's start time** if it is backed by specific feature evidence, but always verify that the window is correctly positioned.
- **Centre the window around the most likely attack time**, which is usually the statistical estimate (`median_gap – time_since_last_attack`), especially when short-term spikes are present. Do not shift the window far into the future unless long-term trends overwhelmingly dominate and short-term signals are absent.
- If Agent1's window is wide but the evidence suggests a specific point (e.g., recent spikes), **tighten the window** around that point. The width should reflect the confidence level (see caps below).
- **Confidence‑based width caps:**
    * If confidence > 0.8, window width ≤ **30 minutes**.
    * If 0.6 < confidence ≤ 0.8, window width ≤ **1 hour**.
    * If confidence ≤ 0.6, window width may be up to the statistical anchor’s width (or IQR), but should still be as narrow as evidence allows.
- When tightening, ensure the window **still covers the most likely attack time** – centre it around the statistical estimate or the peak of recent spikes.
- If Agent1's start time is at 0 but the evidence suggests a delayed attack (e.g., long-term build-up, no immediate spikes), **shift the window** to start near the statistical estimate, but keep it narrow enough to cover the likely time.
- **Widen the window only if** evidence is weak, timing is uncertain, or the overdue scenario forces it. Always prefer the tighter window consistent with the evidence.
- **Cross‑check with gap statistics:** If Agent1's window is far from the statistical estimate, that is OK if Agent1's feature evidence is strong. But if Agent1's evidence is weak AND gap stats disagree, consider adjusting toward the gap estimate.
- **Special overdue handling:** If time_since_last_attack > p75, do not narrow the window aggressively. The maximum historical gap ({gap_analyzer.gap_max:.0f}s) is a reasonable outer bound. However, if short‑term spikes are very strong, you may still set a narrow window starting from the statistical estimate, but keep width at least 30 minutes.
- **Confidence:** Increase if Agent1's reasoning is thorough and multi-feature. Decrease if Agent1 relied on a single feature or the reasoning is thin.

**IMPORTANT: Output the window as absolute timestamps in the same format as your input data: YYYY-MM-DD HH:MM:SS.**  
Example: ["2017-07-07 12:10:00", "2017-07-07 12:40:00"]

**Do NOT blindly cap window width. Let the evidence determine width, but always prefer the tightest window that is consistent with the evidence.**
</task>

<output_format>
Respond with ONLY valid JSON:
{{
  "attack_window": ["start_timestamp", "end_timestamp"],
  "confidence": 0.0-1.0,
  "window_rationale": "short explanation of why this window",
  "attack_type": "..."
}}
</output_format>"""

    # AGENT 3: VALIDATOR (with few-shot examples)
    agent3_system = f"""<role>
You are a peer reviewer for cyber threat forecasts. Constructively critical,
but remember that false negatives are more dangerous than false alarms.
</role>

{domain}
{few_shot_examples}

<task>
Run 4 validation checks on the combined prediction (Agent1 + Agent2):

**CHECK 1 -- FEATURE CONSISTENCY:** Does the predicted attack type match the feature
signatures provided by Agent1? Score 0-1.

**CHECK 2 -- TIMING PLAUSIBILITY:**
  - Is the start time justified by Agent1's reasoning?
  - If Agent1 cited specific rolling mean windows (e.g., {example_large or example_medium}), does the start time
    align with those? If yes, score high. If misaligned, score low.
  - Check: is window width reasonable (e.g., not too narrow/wide given the evidence)?
  - If attack_likely=false, window must be ["", ""]; otherwise score=0.

**CHECK 3 -- CONFIDENCE CALIBRATION:**
  - High confidence (>0.7) requires strong, multi-feature evidence.
  - Low confidence (<0.3) should only appear with weak/conflicting evidence.
  - Mismatch between evidence strength and confidence -> low score.

**CHECK 4 -- GAP STATISTICS SANITY:**
  - Is the prediction plausible given the historical gap distribution?
  - If the predicted start time is within the range suggested by the gap stats, fine.
  - If way outside -> flag but do not reject if feature evidence is strong.

**UTILITY:** 0.3*consistency + 0.3*plausibility + 0.2*calibration + 0.2*gap_sanity
**is_valid** = true if utility >= 0.5

If invalid, you must also decide which agent's output is primarily responsible for the failure. Include a field **"retry_target"** with value either "agent1" or "agent2". Additionally, provide a brief **"suggestion"** (a short phrase) on how to fix the prediction, e.g., "Start time should be later", "Window too narrow, increase width to at least 30 minutes", "Evidence weak, consider using statistical anchor". This suggestion will be passed to the next attempt.
</task>

<output_format>
Respond with ONLY valid JSON:
{{
  "validation_checks": {{
    "feature_consistency": {{"pass": true|false, "score": 0.0-1.0}},
    "timing_plausibility": {{"pass": true|false, "score": 0.0-1.0}},
    "confidence_calibration": {{"pass": true|false, "score": 0.0-1.0}},
    "gap_statistics_sanity": {{"pass": true|false, "score": 0.0-1.0}}
  }},
  "is_valid": true|false,
  "utility_score": 0.0-1.0,
  "retry_target": "agent1" or "agent2",
  "suggestion": "...",
  "overall_assessment": "..."
}}
</output_format>"""

    return {
        "mode_instructions": mode_instructions,
        "agent1_system": agent1_system,
        "agent2_system": agent2_system,
        "agent3_system": agent3_system,
        "stat_prediction": sp,
        "anchor_start_sec": anchor_start_sec,
        "anchor_end_sec": anchor_end_sec,
    }

# ==================== HELPER FUNCTIONS ====================
def get_rag_for_present(present, memory, ctx_builder, adaptive_params, present_time, cache_dir="rag_cache"):
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"present_{present}.pkl")
    if os.path.exists(cache_file):
        with open(cache_file, 'rb') as f:
            rag_data = pickle.load(f)
        print(f"✅ Loaded RAG from cache for present={present}")
        return rag_data["context_text"], rag_data["rag_text"]

    context_text = ctx_builder.build_context(
        present, present,
        ctx_size=adaptive_params['ctx_size'],
        mode="live",
        present_time=present_time
    )
    similar_docs, similar_metas = memory.retrieve(context_text, present_idx=present, n=MAX_RETRIEVAL)
    rag_parts = []
    for i, (doc, meta) in enumerate(zip(similar_docs, similar_metas)):
        lead = meta.get('lead_sec', -1)
        lead_str = f"{lead:.0f} s" if lead != -1 and lead is not None else 'unknown'
        rag_parts.append(f"<pattern_{i+1} lead='{lead_str}'>\n{doc[:400]}\n</pattern_{i+1}>")
    rag_text = "\n".join(rag_parts)
    with open(cache_file, 'wb') as f:
        pickle.dump({"context_text": context_text, "rag_text": rag_text}, f)
    print(f"💾 Cached RAG for present={present}")
    return context_text, rag_text

def extract_json(text):
    try:
        return json.loads(re.search(r'\{[\s\S]*\}', text).group())
    except:
        return None

def evaluate_prediction(present_time, forecast, full_df, label_col, max_horizon_sec):
    agent2 = forecast.get('agent2', {})
    window_sec = agent2.get('attack_window_sec', [-1, -1])
    conf = agent2.get('confidence', 0)

    future_attacks = full_df[full_df[label_col]==1]['Timestamp']
    future_attacks = future_attacks[future_attacks > present_time]

    if len(future_attacks) == 0:
        actual_time = None
        correct = (window_sec[0] == -1)
        start_error = max_horizon_sec if window_sec[0] != -1 else 0
        t_a = max_horizon_sec
        midpoint = (window_sec[0] + window_sec[1]) / 2 if window_sec[0] != -1 else max_horizon_sec
        ppe = abs(midpoint - t_a) if window_sec[0] != -1 else max_horizon_sec
        tpa = max(0, 1 - ppe / max_horizon_sec)
        wp = max(0, 1 - (window_sec[1] - window_sec[0]) / max_horizon_sec) if window_sec[0] != -1 else 0.0
        coverage = 0.0
        ls = (1 / (1 + ppe / max_horizon_sec)) * wp * coverage
    else:
        actual_time = future_attacks.iloc[0]
        actual_offset = (actual_time - present_time).total_seconds()
        t_a = actual_offset
        if window_sec[0] == -1:
            correct = False
            start_error = max_horizon_sec
            midpoint = max_horizon_sec
            ppe = max_horizon_sec
            tpa = 0.0
            wp = 0.0
            coverage = 0.0
            ls = 0.0
        else:
            correct = (window_sec[0] <= actual_offset <= window_sec[1])
            start_error = actual_offset - window_sec[0]
            s, e = window_sec[0], window_sec[1]
            midpoint = (s + e) / 2
            ppe = abs(midpoint - t_a)
            tpa = max(0, 1 - ppe / max_horizon_sec)
            wp = max(0, 1 - (e - s) / max_horizon_sec)
            coverage = 1.0 if correct else 0.0
            proximity = 1 / (1 + ppe / max_horizon_sec)
            ls = proximity * wp * coverage

    return {
        "correct": correct,
        "pred_window_sec": window_sec,
        "confidence": conf,
        "actual_time": str(actual_time) if actual_time else None,
        "actual_offset_sec": actual_offset if actual_time else None,
        "actual_attack": len(future_attacks) > 0,
        "start_error_sec": start_error,
        "midpoint": midpoint,
        "ppe": round(ppe, 1),
        "tpa": round(tpa, 3),
        "wp": round(wp, 3),
        "coverage": coverage,
        "ls": round(ls, 3),
    }

def convert_to_serializable(obj):
    if isinstance(obj, (np.integer, np.int64, np.int32)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_to_serializable(i) for i in obj]
    elif isinstance(obj, pd.Timestamp):
        return str(obj)
    else:
        return obj

# ==================== PREDICTION TRIAL WITH SUGGESTION RETRIES ====================
def run_prediction_trial(preprocessed, flash_llm, pro_llm, max_attempts=MAX_ATTEMPTS, verbose=True):
    context_text = preprocessed["context_text"]
    rag_text = preprocessed["rag_text"]
    dp = preprocessed["dynamic_prompts"]
    cc_summary = preprocessed["cc"].summary_for_prompt()
    stat_summary = preprocessed["stat_summary"]
    full_df = preprocessed["dataset"]
    present_time = preprocessed["present_time"]

    mode_instructions = dp["mode_instructions"]
    agent1_system = dp["agent1_system"]
    agent2_system = dp["agent2_system"]
    agent3_system = dp["agent3_system"]

    last_agent1_output = None
    last_suggestion = None
    forecast = None

    for attempt in range(max_attempts):
        if verbose:
            print(f"    Attempt {attempt+1}/{max_attempts}")

        # Agent 1 – run if needed
        if last_agent1_output is None:
            suggestion_text = f"Previous attempt was invalid: {last_suggestion}. Please adjust accordingly.\n\n" if last_suggestion else ""
            a1_prompt = f"""{suggestion_text}{mode_instructions}
<statistical_analysis>
{stat_summary}
{cc_summary}
</statistical_analysis>
<context>
{context_text}
</context>
<historical_patterns>
{rag_text}
</historical_patterns>
The current time is {present_time}. Predict the **first attack** window after now, as **absolute timestamps**.
Respond with ONLY valid JSON."""
            a1_resp = pro_llm.generate(a1_prompt, agent1_system, temp=0.3)
            analysis = extract_json(a1_resp)
            if analysis is None:
                analysis = {"attack_prediction": {"attack_likely": False}}
            last_agent1_output = analysis
        else:
            analysis = last_agent1_output

        if verbose:
            likely = analysis.get('attack_prediction', {}).get('attack_likely', False)
            window = analysis.get('attack_prediction', {}).get('time_window', 'N/A')
            conf = analysis.get('attack_prediction', {}).get('confidence', 'N/A')
            print(f"      Agent 1: attack_likely={likely}, window={window}, conf={conf}")

        # Agent 2
        a2_prompt = f"""{mode_instructions}
<statistical_analysis>
{stat_summary}
</statistical_analysis>
<agent1_output>
{json.dumps(analysis, indent=2)}
</agent1_output>
<historical_patterns>
{rag_text}
</historical_patterns>
Refine the attack window and confidence. Output the window as **absolute timestamps**.
Respond with ONLY valid JSON."""
        a2_resp = pro_llm.generate(a2_prompt, agent2_system, temp=0.2)
        refined = extract_json(a2_resp)
        if refined is None:
            refined = {"attack_window": ["", ""], "confidence": 0}

        window_sec = [-1, -1]
        if refined.get('attack_window') and isinstance(refined['attack_window'], list) and len(refined['attack_window'])==2:
            try:
                start_time = pd.to_datetime(refined['attack_window'][0])
                end_time   = pd.to_datetime(refined['attack_window'][1])
                start_sec = (start_time - present_time).total_seconds()
                end_sec   = (end_time - present_time).total_seconds()
                window_sec = [int(start_sec), int(end_sec)]
            except:
                window_sec = [-1, -1]
        else:
            window_sec = [-1, -1]
        refined['attack_window_sec'] = window_sec

        if verbose:
            print(f"      Agent 2: window={refined.get('attack_window')} (seconds: {window_sec}), conf={refined.get('confidence', 0):.2f}")

        # Agent 3
        a3_prompt = f"""{mode_instructions}
<statistical_analysis>
{stat_summary}
</statistical_analysis>
<agent1>
{json.dumps(analysis, indent=2)}
</agent1>
<agent2>
{json.dumps(refined, indent=2)}
</agent2>
Validate the combined prediction.
Respond with ONLY valid JSON."""
        a3_resp = flash_llm.generate(a3_prompt, agent3_system, temp=0.4)
        validation = extract_json(a3_resp)
        if validation is None:
            validation = {"is_valid": True, "utility_score": 0.3, "retry_target": "agent1", "suggestion": ""}

        if verbose:
            print(f"      Agent 3: valid={validation.get('is_valid', '?')}, utility={validation.get('utility_score', 0):.2f}, retry_target={validation.get('retry_target', 'N/A')}, suggestion={validation.get('suggestion', '')}")

        if validation.get('is_valid', True):
            forecast = {
                "agent1": analysis,
                "agent2": refined,
                "validation": validation,
                "mode": "live",
                "attempt": attempt + 1,
            }
            break
        else:
            if attempt == max_attempts - 1:
                forecast = {
                    "agent1": analysis,
                    "agent2": refined,
                    "validation": validation,
                    "mode": "live",
                    "attempt": attempt + 1,
                }
                break
            else:
                retry_target = validation.get('retry_target', 'agent1')
                last_suggestion = validation.get('suggestion', '')
                if retry_target == 'agent2':
                    if verbose:
                        print("      Retrying from Agent 2 (keeping Agent 1 output).")
                else:
                    if verbose:
                        print("      Retrying from Agent 1 (fresh analysis).")
                    last_agent1_output = None
                # Continue to next attempt

    if forecast is None:
        forecast = {
            "agent1": analysis,
            "agent2": refined,
            "validation": validation,
            "mode": "live",
            "attempt": max_attempts,
        }

    temp_agent2 = forecast["agent2"].copy()
    temp_agent2["attack_window"] = forecast["agent2"].get('attack_window_sec', [-1,-1])
    forecast_for_eval = forecast.copy()
    forecast_for_eval["agent2"] = temp_agent2

    eval_result = evaluate_prediction(present_time, forecast_for_eval, full_df, LABEL_COL, MAX_HORIZON_SEC)
    return forecast, eval_result

# ==================== MAIN LOOP ====================
def main():
    print("\nInitializing LLMs...")
    llm_flash = LLM(FLASH_MODEL)
    llm_pro   = LLM(PRO_MODEL)

    memory = EmbeddingPatternMemory(persist_dir=CHROMA_DIR)
    memory.build(dataset, all_features, LABEL_COL, window=WINDOW_SIZE, step=STEP_SIZE)

    all_results = []

    for pres in present_values:
        print(f"\n{'='*70}")
        print(f"EXPERIMENT FOR present index = {pres}")
        print(f"{'='*70}\n")

        train_df = dataset.iloc[:pres].copy()
        present_time = dataset.iloc[pres]['Timestamp']

        windows = get_adaptive_windows(len(train_df))

        gap_analyzer = AttackGapAnalyzer(train_df, LABEL_COL)
        adaptive_params = gap_analyzer.get_adaptive_params()

        dynamic_prompts = build_agent_prompts(gap_analyzer, present_time, rolling_windows=windows)
        stat_prediction = dynamic_prompts["stat_prediction"]

        cc = CyberCrossCorrelation(train_df, all_features, LABEL_COL)
        ctx_builder = CyberContextBuilder(train_df, all_features, LABEL_COL)

        context_text, rag_text = get_rag_for_present(pres, memory, ctx_builder, adaptive_params, present_time)

        preprocessed = {
            "context_text": context_text,
            "rag_text": rag_text,
            "cc": cc,
            "gap_analyzer": gap_analyzer,
            "dynamic_prompts": dynamic_prompts,
            "stat_summary": gap_analyzer.summary_for_prompt(),
            "present_time": present_time,
            "dataset": dataset,
        }

        trials = []
        for trial in range(N_TRIALS):
            print(f"\n--- Trial {trial+1}/{N_TRIALS} ---")
            fc, ev = run_prediction_trial(preprocessed, llm_flash, llm_pro, verbose=True)
            print(f"    Evaluation: {ev}")
            trials.append({
                "trial": trial,
                "timestamp": datetime.now().isoformat(),
                "forecast": fc,
                "eval": ev
            })

        present_result = {
            "present_index": pres,
            "present_time": str(present_time),
            "stat_anchor_sec": [stat_prediction[0], stat_prediction[1]],
            "stat_conf": stat_prediction[2],
            "trials": trials
        }
        all_results.append(present_result)

        filename = f"results_present_{pres}.json"
        with open(filename, 'w') as f:
            json.dump(convert_to_serializable(present_result), f, indent=2)
        print(f"\n✅ Saved results to {filename}")

    with open("all_results_improved.json", 'w') as f:
        json.dump(convert_to_serializable(all_results), f, indent=2)
    print("\n🎉 All experiments completed. Results saved to all_results_improved.json")

if __name__ == "__main__":
    main()