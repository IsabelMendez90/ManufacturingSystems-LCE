"""Local Ollama transport with fixed model identity and native response retention."""
import platform
from pathlib import Path
import hashlib
import re
import time
from urllib.parse import urlparse
import requests
from .common import digest, now


def payload(config, messages, repetition):
    options = {'temperature': config['temperature'], 'top_p': config['top_p'],
               'top_k': config['top_k'], 'min_p': config['min_p'],
               'repeat_penalty': config['repeat_penalty'],
               'num_ctx': config['num_ctx'], 'num_predict': config['max_tokens']}
    if config['seed_policy'] == 'per_repetition':
        options['seed'] = config['seed_base'] + repetition
    return {'model': config['model'], 'messages': messages, 'stream': False,
            'options': options, 'keep_alive': config.get('keep_alive', '10m')}


class Ollama:
    expected_provider_names = {'ollama-local'}

    def __init__(self, config, session=None):
        self.config = config
        self.session = session or requests.Session()
        self.session.trust_env = False  # Never send localhost requests through an HTTP proxy.
        self.base = config.get('base_url', 'http://127.0.0.1:11434').rstrip('/')
        url = urlparse(self.base)
        if url.scheme != 'http' or url.hostname not in ('localhost', '127.0.0.1', '::1'):
            raise ValueError('The local experiment requires a loopback Ollama endpoint')

    def _get(self, path):
        response = self.session.get(self.base + path, timeout=20)
        response.raise_for_status()
        return response.json()

    def identity(self):
        version = self._get('/api/version')['version']
        if version != self.config['ollama_version']:
            raise ValueError('Ollama version differs from the reviewed local protocol')
        matches = [m for m in self._get('/api/tags')['models'] if m['name'] == self.config['model']]
        if len(matches) != 1 or matches[0]['digest'] != self.config['model_digest']:
            raise ValueError('Local model is missing or its manifest digest changed')
        if matches[0]['details']['quantization_level'] != self.config['quantization']:
            raise ValueError('Local quantization differs from the frozen protocol')
        return {'server_version': version, 'model': matches[0]}

    def preflight(self, config):
        identity = self.identity()
        response = self.session.post(self.base + '/api/show', json={'model': config['model']}, timeout=30)
        response.raise_for_status()
        show = response.json()
        architecture = show['model_info']['general.architecture']
        maximum = show['model_info'][architecture + '.context_length']
        if config['num_ctx'] > maximum:
            raise ValueError('Requested context exceeds model metadata capacity')
        weights = self.weight_identity(show)
        return {'retrieved_at': now(), 'backend': 'ollama', 'identity': identity,
                'show': show, 'weight_file': weights, 'template_sha256': digest(show.get('template', '')),
                'parameters_sha256': digest(show.get('parameters', '')),
                'host_platform': platform.platform(), 'running_models': self._get('/api/ps'),
                'seed_effective': 'Requires empirical identical-input diagnostic; no determinism guarantee'}

    def weight_identity(self, show):
        match = re.search(r'^FROM (.+)$', show.get('modelfile', ''), re.M)
        if not match:
            raise ValueError('Cannot identify local weight file from Ollama metadata')
        path = Path(match.group(1).strip().strip('"'))
        with path.open('rb') as stream:
            sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if sha != self.config['model_weight_sha256']:
            raise ValueError('Local binary weight SHA-256 differs from the reviewed protocol')
        return {'file_name': path.name, 'sha256': sha, 'bytes': path.stat().st_size}

    def validate_route(self, config, preflight):
        if preflight['identity']['model']['digest'] != config['model_digest']:
            raise ValueError('Preflight model digest mismatch')
        return {'provider_name': 'ollama-local', 'tag': config['model_digest']}

    def generate(self, request):
        identity_before = self.identity()
        options = request['options']
        # For this byte-fallback tokenizer, UTF-8 bytes bound text token count conservatively.
        # Reserve additional context for the fixed chat template. Never silently truncate.
        context_bound = sum(len(m['content'].encode('utf-8')) for m in request['messages']) + 512 + options['num_predict']
        if context_bound > options['num_ctx']:
            raise ValueError('Input byte bound + template reserve + output budget exceeds num_ctx')
        start = time.perf_counter()
        response = self.session.post(self.base + '/api/chat', json=request,
                                     timeout=(15, self.config.get('request_timeout_seconds', 1800)))
        response.raise_for_status()
        native = response.json()
        elapsed = time.perf_counter() - start
        if native.get('error') or not native.get('done') or 'message' not in native:
            raise RuntimeError('Ollama returned an error or incomplete native response')
        identity_after = self.identity()
        if identity_before != identity_after:
            raise RuntimeError('Local model/runtime identity changed during inference')
        running = self._get('/api/ps')
        active = [m for m in running['models'] if m.get('digest') == self.config['model_digest']]
        if len(active) != 1 or active[0].get('context_length') != options['num_ctx']:
            raise RuntimeError('Unable to confirm the requested effective context in Ollama runtime')
        used = native.get('prompt_eval_count')
        if used is not None and used + options['num_predict'] > options['num_ctx']:
            raise RuntimeError('Observed prompt leaves insufficient context for the frozen output budget')
        return {'id': digest({'created_at': native.get('created_at'), 'request': request}),
                'model': native.get('model'), 'provider': 'ollama-local',
                'model_digest': self.config['model_digest'],
                'choices': [{'message': native['message'], 'finish_reason': native.get('done_reason')}],
                'usage': {'prompt_tokens': native.get('prompt_eval_count'),
                          'completion_tokens': native.get('eval_count'), 'cost': None},
                'cost_basis': 'Local compute; API invoice not applicable; energy/hardware cost unmeasured',
                'runtime_identity': identity_before, 'running_models_after': running,
                'ollama_native_response': native}, elapsed
