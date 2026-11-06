"""Extract per-packet agent results from a workflow journal.jsonl into [{packet, <key>}] (read-only on the journal).

The journal records 'started' events (agentId, label = packet file stem) and 'result' events (agentId, result = the
agent's structured output). If an agent ran more than once for the same label, the last result wins.
Usage: python -I -X utf8 extract_journal_results.py --journal <journal.jsonl> --key reviews|items --out <file.json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--key', required=True, choices=['reviews', 'items'])
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    labels, results, tools = {}, {}, {}
    for line in args.journal.open(encoding='utf-8'):
        event = json.loads(line)
        if event.get('type') == 'started':
            labels[event['agentId']] = event['label']
        elif event.get('type') == 'result':
            results[event['agentId']] = event.get('result')
            tools[event['agentId']] = event.get('toolsUsed')
    out, by_label = [], {}
    for agent, result in results.items():
        label = labels[agent]
        by_label[label] = {'packet': f'{label}.json', args.key: (result or {}).get(args.key), 'agent_id': agent,
                           'tools_used': tools[agent]}
    out = [by_label[k] for k in sorted(by_label)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, ensure_ascii=False) + '\n', encoding='utf-8', newline='\n')
    unexpected_tools = sorted({t for v in tools.values() for t in (v or [])} - {'Read', 'StructuredOutput'})
    print(f'packets={len(out)} empty={sum(1 for o in out if not o[args.key])} unexpected_tools={unexpected_tools}')


if __name__ == '__main__':
    main()
