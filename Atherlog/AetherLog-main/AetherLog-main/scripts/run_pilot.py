import argparse
import os
import sys

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from configs.config_parser import load_config, merge_args_with_config
from scripts.build_kg import build_knowledge_graph
from scripts.preprocess import preprocess_rcaeval
from scripts.rca_inference import run_rca_inference


def main():
    default_cfg = os.path.abspath(os.path.join(BASE_DIR, 'configs', 'config.yaml'))
    parser = argparse.ArgumentParser(description='Run AetherLog RCAEval Pilot End-to-End')
    parser.add_argument('--config', type=str, default=default_cfg)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--reprocess', action='store_true', help='Recompute train/test log digests from parquet')
    args = parser.parse_args()

    config = load_config(args.config)
    config = merge_args_with_config(args, config)
    out_dir = os.path.abspath(os.path.join(BASE_DIR, config['output_dir']))
    train_ok = os.path.exists(os.path.join(out_dir, 'train_logs.jsonl'))
    test_ok = os.path.exists(os.path.join(out_dir, 'test_logs.jsonl'))

    print('=== Phase 1: Preprocessing RCAEval RE2 Logs ===')
    if args.reprocess or not (train_ok and test_ok):
        preprocess_rcaeval(args.config)
    else:
        print('Reusing existing train_logs.jsonl and test_logs.jsonl (pass --reprocess to rebuild).')

    print('\n=== Phase 2: Offline KG Construction (Gemini + TF-IDF + DBSCAN) ===')
    build_knowledge_graph(config)

    print('\n=== Phase 3: Online AetherLog Inference & Evaluation ===')
    run_rca_inference(config)


if __name__ == '__main__':
    main()
