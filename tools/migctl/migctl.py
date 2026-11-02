#!/usr/bin/env python3
"""Read-only, offline views of MIG CRD exports (Python 3.9+)."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

UNKNOWN = 'unknown'


def load(path):
    text = Path(path).read_text(encoding='utf-8')
    try:
        docs = [json.loads(text)]
    except json.JSONDecodeError:
        try:
            import yaml
        except ImportError as exc:
            raise ValueError('YAML requires PyYAML; alternatively export with kubectl -o json') from exc
        try:
            docs = list(yaml.safe_load_all(text))
        except yaml.YAMLError as exc:
            raise ValueError(f'invalid JSON/YAML: {exc}') from exc
    resources = []
    for doc in docs:
        if not isinstance(doc, dict):
            raise ValueError('each document must be a resource object')
        items = doc.get('items', [doc])
        if not isinstance(items, list) or any(not isinstance(x, dict) for x in items):
            raise ValueError('items must be a list of resource objects')
        resources.extend(items)
    return resources


def table(headers, rows):
    rows = [[str(x) for x in r] for r in [headers] + rows]
    widths = [max(len(r[i]) for r in rows) for i in range(len(headers))]
    return '\n'.join('  '.join(v.ljust(w) for v, w in zip(r, widths)).rstrip() for r in rows)


def plans(resources):
    return sorted((r for r in resources if r.get('kind') == 'MigActionPlan'),
                  key=lambda r: (r.get('metadata', {}).get('creationTimestamp', ''),
                                 r.get('metadata', {}).get('name', '')), reverse=True)


def detail(p):
    spec, status = p.get('spec', {}), p.get('status', {})
    summary = spec.get('summary', {})
    source, target = summary.get('sourceGpuCount'), summary.get('targetGpuCount', spec.get('targetGpuCount'))
    duration = status.get('transitionExecution', {}).get('durationsSeconds', {}).get('total')
    return [p.get('metadata', {}).get('name', UNKNOWN),
            spec.get('planningInput', {}).get('triggerReason') or UNKNOWN,
            f'{source if source is not None else UNKNOWN}→{target if target is not None else UNKNOWN}',
            UNKNOWN, f'{duration:g}s' if isinstance(duration, (float, int)) else UNKNOWN,
            status.get('phase', UNKNOWN)]


def status_view(resources):
    registries = [r for r in resources if r.get('kind') == 'PhysicalGpuRegistry']
    rows = []
    for reg in registries:
        status = reg.get('status', {})
        gpus = status.get('currentAllocation', {}).get('gpus')
        if not isinstance(gpus, dict) or not gpus:
            gpus = status.get('bindings', {})
        for gpu_id, gpu in sorted(gpus.items()):
            workloads = Counter(b.get('model', UNKNOWN) for b in gpu.get('runtimeBindings', []))
            rows.append([gpu_id, gpu.get('node', UNKNOWN),
                         '+'.join(d.get('profile', '?') for d in gpu.get('migDevices', [])) or UNKNOWN,
                         gpu.get('state', UNKNOWN),
                         ', '.join(f'{k} x{v}' for k, v in sorted(workloads.items())) or UNKNOWN])
    return table(['GPU', 'NODE', 'OBSERVED LAYOUT', 'STATE', 'WORKLOADS'], rows) + \
        '\nSnapshot only; freshness and committed capacity: unknown'


def explain(p):
    row = detail(p)
    spec, status = p.get('spec', {}), p.get('status', {})
    lines = [f'Plan: {row[0]}', f'Trigger: {row[1]}', f'GPUs (source → target): {row[2]}',
             f'Executor duration: {row[4]} | Result: {row[5]}', 'Kept instances: unknown',
             'GPU reduction is a target count delta, not verified savings.']
    summary = spec.get('summary', {})
    a, b = summary.get('sourceGpuCount'), summary.get('targetGpuCount', spec.get('targetGpuCount'))
    if isinstance(a, int) and isinstance(b, int):
        lines.append(f'Target GPU reduction: {a-b:+d}')
    lines.append('Before layout: unknown (plan stores a reference, not a historical snapshot)')
    lines.append('Target layout:')
    for gpu in spec.get('targetAllocationPlan', {}).get('gpuLayouts', []):
        layout = '+'.join(s.get('profile', '?') for s in gpu.get('slots', [])) or gpu.get('template', UNKNOWN)
        lines.append(f"  {gpu.get('node', UNKNOWN)}/{gpu.get('gpu', UNKNOWN)}: {layout}")
    actions = {x.get('id'): x for x in status.get('actionStatuses', [])}
    nodes = spec.get('actionDag', {}).get('nodes') or spec.get('abstractActions', [])
    lines.append('Actions (recorded status; missing = unknown):')
    for node in nodes:
        action = actions.get(node.get('id'), {})
        lines.append(f"  {node.get('id', '?')} {node.get('type', '?')}: {action.get('status', UNKNOWN)}; depends on {', '.join(node.get('dependsOn', [])) or '-'}")
        if action.get('message'):
            lines.append(f"    {action['message']}")
    if status.get('message'):
        lines.append(f"Message: {status['message']}")
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--file', required=True, help='JSON or YAML CRD export, including Kubernetes List')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('status')
    sub.add_parser('history')
    sub.add_parser('explain').add_argument('plan')
    args = parser.parse_args(argv)
    try:
        resources = load(args.file)
        if args.command == 'status':
            if not any(r.get('kind') == 'PhysicalGpuRegistry' for r in resources):
                raise ValueError('no PhysicalGpuRegistry in input')
            output = status_view(resources)
        elif args.command == 'history':
            if not plans(resources):
                raise ValueError('no MigActionPlan in input')
            output = table(['PLAN', 'TRIGGER', 'GPUs', 'KEPT', 'DURATION', 'RESULT'], [detail(p) for p in plans(resources)])
        else:
            matches = [p for p in plans(resources) if p.get('metadata', {}).get('name') == args.plan]
            if len(matches) != 1:
                raise ValueError(f'expected one plan named {args.plan!r}, found {len(matches)}; export one namespace')
            output = explain(matches[0])
        print(output)
        return 0
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(f'migctl: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
