"""Explicit provider routing. No automatic retries of potentially paid requests."""
import os
import time
import requests
from .common import now

BASE = 'https://openrouter.ai/api/v1'


class OpenRouter:
    def __init__(self, session=None):
        self.session = session or requests.Session()

    def preflight(self, config):
        r = self.session.get(f"{BASE}/models/{config['model']}/endpoints", timeout=30)
        r.raise_for_status()
        payload = r.json()
        endpoints = payload.get('data', {}).get('endpoints', [])
        return {'retrieved_at': now(), 'model': config['model'], 'response': payload,
                'active_endpoints': endpoints,
                'seed_effective': 'unverified; advertised support does not prove determinism',
                'exact_weight_revision': 'unverified unless documented by the selected provider'}

    def validate_route(self, config, preflight):
        if not config.get('provider'):
            raise ValueError('Select one exact provider endpoint after preflight')
        endpoints = preflight.get('active_endpoints', [])
        selected = [e for e in endpoints if config['provider'] in
                    (e.get('tag'), e.get('provider_name'), e.get('name'))]
        if len(selected) != 1:
            raise ValueError('Provider must match exactly one active endpoint tag/name')
        endpoint = selected[0]
        context = endpoint.get('context_length')
        # Character count conservatively bounds text token count for the initial checks.
        if context and config['prompt_character_limit'] + config['max_tokens'] > context:
            raise ValueError('Endpoint context is too small for the conservative input/output budget')
        supported = endpoint.get('supported_parameters', [])
        required = {'temperature', 'top_p', 'max_tokens'}
        if config['seed_policy'] == 'per_repetition':
            required.add('seed')
        if not required.issubset(supported):
            raise ValueError(f'Endpoint does not advertise parameters: {required - set(supported)}')
        return endpoint

    def generate(self, payload):
        key = os.environ.get('OPENROUTER_API_KEY')
        if not key:
            raise RuntimeError('OPENROUTER_API_KEY environment variable is required')
        start = time.perf_counter()
        response = self.session.post(BASE + '/chat/completions', json=payload,
                                     headers={'Authorization': f'Bearer {key}'}, timeout=(15, 180))
        # Do not include response bodies in exceptions; they may echo credentials or input.
        if response.status_code != 200:
            raise RuntimeError(f'OpenRouter HTTP {response.status_code}; no automatic retry')
        data = response.json()
        if 'error' in data or not data.get('choices'):
            raise RuntimeError('OpenRouter returned an error or no choices')
        return data, time.perf_counter() - start


def payload(config, messages, repetition):
    result = {'model': config['model'], 'messages': messages,
              'temperature': config['temperature'], 'top_p': config['top_p'],
              'max_tokens': config['max_tokens'], 'stream': False,
              'provider': {'only': [config['provider']], 'allow_fallbacks': False,
                           'require_parameters': True}}
    if config['seed_policy'] == 'per_repetition':
        result['seed'] = config['seed_base'] + repetition
    return result
