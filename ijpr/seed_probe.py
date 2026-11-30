"""Optional backend-aware identical-input diagnostic, never run automatically."""
from pathlib import Path
from .benchmark import lock
from .common import digest, now, read_json, write_json
from .backends import payload


def probe(config, messages, client, directory, repeats=3):
    """Run only with a verified route and authorized pilot; keep separate from benchmark."""
    if config['seed_policy'] != 'per_repetition' or repeats < 2:
        raise ValueError('Use per_repetition seed policy and at least two diagnostic calls')
    directory = Path(directory)
    file = directory / 'seed_probe.json'
    request = payload(config, messages, 0)
    with lock(directory / '.probe.lock'):
        state = read_json(file) if file.exists() else {'request': request, 'calls': [], 'started_at': now()}
        if state['request'] != request:
            raise ValueError('Probe configuration changed')
        if any(c['status'] != 'received' for c in state['calls']):
            raise RuntimeError('Reconcile uncertain inference call before resuming')
        for _ in range(len(state['calls']), repeats):
            entry = {'status': 'pending', 'started_at': now()}
            state['calls'].append(entry); write_json(file, state)
            data, elapsed = client.generate(request)
            entry.update(status='received', response=data, latency_seconds=elapsed,
                         response_hash=digest(data['choices'][0]['message']['content']))
            write_json(file, state)
        state['identical_text_in_this_probe'] = len({c['response_hash'] for c in state['calls']}) == 1
        state['interpretation'] = ('Finite repeatability check, not proof of deterministic inference or '
                                   'guaranteed seed support. Retain endpoint and backend fingerprint metadata.')
        write_json(file, state)
    return state
