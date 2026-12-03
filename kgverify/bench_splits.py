"""Predeclared panels. Select groups from provenance, never from observed test outcomes."""
from __future__ import annotations

from typing import Any


def panels(catalog: dict[str, dict[str, Any]], backend: str) -> dict[str, dict]:
    groups = {r['lineage'] for r in catalog.values()}
    if not groups or any(not group for group in groups):
        raise ValueError('Every implementation needs an ancestry group')
    rules = ([('implementation', 'op', {'rmsnorm', 'fused'}),
              ('unseen_family', 'family', {'normalization'}),
              ('unseen_fault', 'fault', {'stale'})] if backend == 'cpu' else
             [('add_to_relu', 'op', {'relu'}), ('relu_to_add', 'op', {'add'})])
    result = {}
    for panel, field, held in rules:
        held_groups = {r['lineage'] for r in catalog.values() if r[field] in held}
        train = sorted(k for k, r in catalog.items() if r['lineage'] not in held_groups)
        test = sorted(k for k, r in catalog.items() if r['lineage'] in held_groups and
                      (field != 'fault' or r['label'] == 'valid' or r['fault'] in held))
        if not train or not test or {catalog[k]['lineage'] for k in train} & {catalog[k]['lineage'] for k in test}:
            raise ValueError(f'Empty or overlapping split in {panel}')
        result[panel] = {'field': field, 'held_values': sorted(held), 'train': train, 'test': test,
                         'excluded': sorted(catalog.keys() - set(train) - set(test))}
    return result
