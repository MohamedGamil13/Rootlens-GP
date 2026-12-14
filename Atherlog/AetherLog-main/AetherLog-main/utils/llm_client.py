import json
import os
import re
import time
import requests

from utils.env_loader import load_dotenv


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    m = re.match(r'^```(?:json)?\s*\n?(.*?)\n?```$', text, re.S)
    if m:
        return m.group(1).strip()
    return text


class GeminiClient:
    """Lightweight REST client for Google Gemini API with token & latency tracking."""

    BASE_URL = 'https://generativelanguage.googleapis.com/v1beta/models'

    def __init__(self, llm_config: dict):
        load_dotenv()
        env_var = llm_config.get('api_key_env', 'GEMINI_API_KEY')
        self.api_key = os.getenv(env_var, '').strip()
        if not self.api_key or self.api_key == 'your_gemini_api_key_here':
            raise ValueError(
                f"Missing {env_var}. Please paste your Gemini API key into .env ({env_var}=...)."
            )

        env_model = os.getenv('GEMINI_MODEL', '').strip()
        self.model = env_model or llm_config.get('model', 'gemini-2.5-flash')
        self.temperature = float(llm_config.get('temperature', 0.2))
        self.max_output_tokens = int(llm_config.get('max_output_tokens', 2048))
        self.thinking_budget = llm_config.get('thinking_budget', 0)
        self.timeout_s = int(llm_config.get('timeout_s', 60))
        self.max_retries = int(llm_config.get('max_retries', 4))

        self.usage_log = []

    def generate(self, prompt: str, expect_json: bool = True, stage: str = 'unknown'):
        url = f'{self.BASE_URL}/{self.model}:generateContent'
        headers = {
            'Content-Type': 'application/json',
            'x-goog-api-key': self.api_key,
        }
        gen_cfg = {
            'temperature': self.temperature,
            'maxOutputTokens': self.max_output_tokens,
        }
        if expect_json:
            gen_cfg['responseMimeType'] = 'application/json'
        if self.thinking_budget is not None and '2.5' in self.model:
            gen_cfg['thinkingConfig'] = {'thinkingBudget': int(self.thinking_budget)}

        payload = {
            'contents': [{'role': 'user', 'parts': [{'text': prompt}]}],
            'generationConfig': gen_cfg,
        }

        last_err = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
                latency = time.perf_counter() - t0
                if resp.status_code in (429, 500, 502, 503, 504):
                    wait = min(2 ** attempt * 1.5, 20.0)
                    last_err = RuntimeError(f'HTTP {resp.status_code}: {resp.text[:300]}')
                    time.sleep(wait)
                    continue
                if resp.status_code != 200:
                    raise RuntimeError(f'Gemini API HTTP {resp.status_code}: {resp.text[:500]}')

                data = resp.json()
                candidates = data.get('candidates', [])
                if not candidates:
                    raise RuntimeError(f'No candidates returned: {json.dumps(data)[:400]}')

                parts = candidates[0].get('content', {}).get('parts', [])
                raw_text = ''.join(p.get('text', '') for p in parts).strip()

                meta = data.get('usageMetadata', {})
                usage = {
                    'stage': stage,
                    'latency_s': round(latency, 4),
                    'prompt_tokens': int(meta.get('promptTokenCount', 0)),
                    'output_tokens': int(meta.get('candidatesTokenCount', 0)),
                    'thoughts_tokens': int(meta.get('thoughtsTokenCount', 0)),
                    'total_tokens': int(meta.get('totalTokenCount', 0)),
                }
                self.usage_log.append(usage)

                if expect_json:
                    cleaned = _strip_json_fences(raw_text)
                    parsed = json.loads(cleaned)
                    return parsed, usage
                return raw_text, usage

            except (requests.RequestException, json.JSONDecodeError, RuntimeError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(min(2 ** attempt * 1.5, 15.0))
                    continue
                raise RuntimeError(f'Gemini call failed after retries ({stage}): {last_err}') from exc

    def summary_stats(self) -> dict:
        if not self.usage_log:
            return {
                'calls': 0,
                'prompt_tokens': 0,
                'output_tokens': 0,
                'thoughts_tokens': 0,
                'total_tokens': 0,
                'total_latency_s': 0.0,
                'avg_latency_s': 0.0,
                'by_stage': {},
            }
        by_stage = {}
        for u in self.usage_log:
            st = by_stage.setdefault(u['stage'], {
                'calls': 0, 'prompt_tokens': 0, 'output_tokens': 0,
                'thoughts_tokens': 0, 'total_tokens': 0, 'latency_s': 0.0
            })
            st['calls'] += 1
            st['prompt_tokens'] += u['prompt_tokens']
            st['output_tokens'] += u['output_tokens']
            st['thoughts_tokens'] += u['thoughts_tokens']
            st['total_tokens'] += u['total_tokens']
            st['latency_s'] = round(st['latency_s'] + u['latency_s'], 4)

        total_lat = sum(u['latency_s'] for u in self.usage_log)
        return {
            'calls': len(self.usage_log),
            'prompt_tokens': sum(u['prompt_tokens'] for u in self.usage_log),
            'output_tokens': sum(u['output_tokens'] for u in self.usage_log),
            'thoughts_tokens': sum(u['thoughts_tokens'] for u in self.usage_log),
            'total_tokens': sum(u['total_tokens'] for u in self.usage_log),
            'total_latency_s': round(total_lat, 4),
            'avg_latency_s': round(total_lat / len(self.usage_log), 4),
            'by_stage': by_stage,
        }
