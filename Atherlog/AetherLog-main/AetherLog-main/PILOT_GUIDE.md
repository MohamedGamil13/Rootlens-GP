# AetherLog Pilot Adaptation for RootLens (RCAEval RE2)

This branch (`feat-aetherlog-feasibility`) adapts the AetherLog framework (`ISSRE'25`) to the **RCAEval RE2** dataset (`data/re2ob_*`, `data/re2ss_*`, `data/re2tt_*`) to test its feasibility and accuracy on microservice root-cause localization (`root_service`) and fault-type classification (`fault_type`).

## Customizations Made
1. **RCAEval RE2 Data Adapter (`scripts/preprocess.py`)**
   - Reads `logs.parquet` (`timestamp`, `container_name`, `message`) and `inject_time.txt`.
   - Compresses 80k–270k+ raw log rows per case into a leak-free `log_digest` using pre/post-injection rates, error deltas, template novelty, anomaly lag, and representative novel/error log events.
   - Creates a strictly disjoint split: **18 offline KG training cases** (`rep == 1`, 1 per fault type × 3 systems) and **15 held-out pilot test cases** (`rep >= 2`, 5 per system stratified across services and fault types).
2. **Gemini API Client (`utils/llm_client.py`)**
   - Uses Google Gemini (`gemini-2.5-flash` by default) via REST API, loading `GEMINI_API_KEY` from `.env`.
   - Tracks prompt/output/thinking tokens and latency per pipeline stage.
3. **Zero-Download TF-IDF Entity Representation (`utils/embeddings.py`, `scripts/align_entities.py`)**
   - Replaces the unavailable `BigLog` model with a scikit-learn `TfidfVectorizer` (`word (1,2)` + `char_wb (3,5)` with L2 normalization).
   - Performs DBSCAN cosine clustering and centroid-based canonical entity normalization (`scripts/align_entities.py`).
4. **Offline KG & Online Inference (`scripts/build_kg.py`, `scripts/recall_entities.py`, `scripts/rca_inference.py`)**
   - Builds a directed redundancy-free KG (`networkx`) with consolidated edge relations and historical `(service, fault_type)` associations.
   - Runs online 3-step inference: Log Summarization → Entity Extraction & Top-3 KG Recall → CoT RCA predicting **both** `root_service` and `fault_type`.
5. **Evaluation (`scripts/evaluate.py`)**
   - Reports Top-1, Top-3, MRR@3, Macro-Precision, Macro-Recall, Macro-F1 for `root_service`, `fault_type`, and joint `(service + fault_type)`, broken down by system and by `data/feas_cases.csv` log-visibility tier, along with token usage and latency.

## How to Run
1. Paste your Gemini API key into `.env` at the repository root:
   ```env
   GEMINI_API_KEY=your_actual_key_here
   GEMINI_MODEL=gemini-2.5-flash
   ```
2. Run the full pilot pipeline from the repo root:
   ```powershell
   python Atherlog\AetherLog-main\AetherLog-main\scripts\run_pilot.py
   ```
   Or run each stage individually:
   ```powershell
   python Atherlog\AetherLog-main\AetherLog-main\scripts\preprocess.py
   python Atherlog\AetherLog-main\AetherLog-main\scripts\build_kg.py
   python Atherlog\AetherLog-main\AetherLog-main\scripts\rca_inference.py
   ```
