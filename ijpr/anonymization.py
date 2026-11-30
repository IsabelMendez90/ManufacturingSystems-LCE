"""Researcher-only exporter. Never serve the private benchmark directory to raters."""
from pathlib import Path
import argparse
import re
import secrets
from .common import read_json, write_json, digest


def plain(text):
    # Remove only presentation syntax; retain headings, wording, numbers, and order.
    text = re.sub(r'^\s*(?:#+\s*)?\[([^\]\n]+)\]\s*$', r'\1', text, flags=re.M)
    text = re.sub(r'^\s*[-*]\s+', '', text, flags=re.M)
    text = text.replace('**', '').replace('__', '')
    return text.strip()


def export_blind(benchmark, public, private, mode='pilot'):
    benchmark, public, private = map(Path, (benchmark, public, private))
    if public.resolve() == private.resolve() or public.resolve() in private.resolve().parents:
        raise ValueError('Private key must be outside the served public directory')
    if (private / 'correspondence.json').exists():
        raise ValueError('Private correspondence already exists. Use a new study directory.')
    if public.exists() and any(public.iterdir()):
        raise ValueError('Use a new empty package directory; do not replace existing assignments')
    protocol = read_json(benchmark / 'protocol.json')
    items, key = [], []
    for path in sorted((benchmark / 'runs').glob('*.json')):
        r = read_json(path)
        if r.get('protocol_id') != protocol['protocol_id']:
            raise ValueError('Run protocol does not match benchmark manifest')
        if r.get('status') not in ('complete', 'verification_failed'):
            continue
        anon = secrets.token_hex(8)
        original = r['final_response']
        text = plain(original)
        items.append({'plan_id': anon, 'typology': r['typology'], 'text': text,
                      'scenario': protocol['configuration']['scenario']})
        key.append({'plan_id': anon, 'run_id': r['run_id'], 'condition': r['condition'],
                    'typology': r['typology'], 'repetition': r['repetition'],
                    'source_sha256': digest(original), 'display_sha256': digest(text)})
    if not items:
        raise ValueError('No eligible plans; incomplete/error outputs are retained privately and reported separately')
    # Private correspondence is never written inside the rater package.
    write_json(private / 'correspondence.json', key)
    write_json(public / 'plans.json', {'mode': mode, 'items': items,
                                      'endpoint': 'final plan only; stage views retained as secondary artifacts'})
    return len(items)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('benchmark'); p.add_argument('public'); p.add_argument('private')
    p.add_argument('--mode', choices=['pilot', 'definitive'], default='pilot')
    args = p.parse_args()
    print(export_blind(args.benchmark, args.public, args.private, args.mode))


if __name__ == '__main__':
    main()
