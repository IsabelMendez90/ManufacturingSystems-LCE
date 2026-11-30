"""Select an explicitly configured backend without model or provider fallbacks."""
from .openrouter import OpenRouter, payload as router_payload
from .ollama import Ollama, payload as ollama_payload


def make_client(config):
    backend = config.get('backend', 'openrouter')
    if backend == 'ollama':
        return Ollama(config)
    if backend == 'openrouter':
        return OpenRouter()
    raise ValueError('Unknown inference backend')


def payload(config, messages, repetition):
    backend = config.get('backend', 'openrouter')
    if backend == 'ollama':
        return ollama_payload(config, messages, repetition)
    if backend == 'openrouter':
        return router_payload(config, messages, repetition)
    raise ValueError('Unknown inference backend')
