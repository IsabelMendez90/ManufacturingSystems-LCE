import argparse
import json
from pathlib import Path
from .common import ROOT, read_json, write_json, now
from .benchmark import run
from .backends import make_client


def main():
    parser = argparse.ArgumentParser(description='Controlled IJPR experiment, no calls by default')
    parser.add_argument('command', choices=['prepare', 'preflight', 'run'])
    parser.add_argument('--config', type=Path, default=ROOT / 'config/ollama_experiment.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'outputs/ollama_review_v2')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--max-plans', type=int, default=1)
    args = parser.parse_args()
    c = read_json(args.config)
    if args.max_plans < 1:
        parser.error('--max-plans must be positive')
    if args.command == 'preflight':
        client = make_client(c)
        result = client.preflight(c)
        client.validate_route(c, result)
        write_json(args.out / 'preflight.json', result)
        print('Endpoint metadata saved. No generation requested.')
    else:
        print(json.dumps(run(c, args.out, live=args.live and args.command == 'run',
                             max_plans=args.max_plans), indent=2))


if __name__ == '__main__':
    main()
