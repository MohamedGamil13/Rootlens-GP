import argparse
import os
import yaml


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def parse_args():
    default_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), 'config.yaml'))
    parser = argparse.ArgumentParser(description='AetherLog Configuration')
    parser.add_argument('--config', type=str, default=default_cfg, help='Path to YAML config')
    parser.add_argument('--output_dir', type=str, help='Override output directory')
    parser.add_argument('--model', type=str, help='Override Gemini model name')
    return parser.parse_args()


def merge_args_with_config(args, config):
    if getattr(args, 'output_dir', None):
        config['output_dir'] = args.output_dir
    if getattr(args, 'model', None):
        config.setdefault('llm', {})['model'] = args.model
    return config
