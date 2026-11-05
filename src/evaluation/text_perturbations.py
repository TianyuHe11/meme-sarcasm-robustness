"""Deterministic text stress tests; source strings and dataset files are never changed."""
from __future__ import annotations

import hashlib
import json
import math
import re
import string

OPERATIONS = {'clean', 'char_delete', 'char_substitute', 'word_delete', 'no_text'}


def fingerprint(protocol):
    payload = json.dumps(protocol, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def ranked_positions(positions, sample_id, operation, seed):
    def key(position):
        payload = f'{seed}\0{operation}\0{sample_id}\0{position}'.encode('utf-8')
        return hashlib.sha256(payload).digest(), position
    return sorted(positions, key=key)


def perturb_text(text, sample_id, condition, protocol):
    operation, rate = condition['operation'], condition['rate']
    if operation not in OPERATIONS or not math.isfinite(rate) or not 0 <= rate <= 1:
        raise ValueError('Invalid text perturbation operation/rate')
    sentinel = protocol['no_text_sentinel']
    if not isinstance(text, str) or not isinstance(sample_id, str) or not sample_id:
        raise ValueError('Expected source text and a non-empty sample ID')
    population, selected = [], []
    result = text
    if operation == 'no_text':
        result = sentinel
    elif operation != 'clean' and text != sentinel:
        if operation == 'word_delete':
            spans = list(re.finditer(r'\S+', text))
            population = list(range(len(spans)))
        else:
            population = [i for i, char in enumerate(text) if char in string.ascii_letters+string.digits]
        count = math.floor(rate*len(population))
        selected = sorted(ranked_positions(population, sample_id, operation, protocol['perturbation_seed'])[:count])
        chosen = set(selected)
        if operation == 'word_delete':
            starts = {span.start(): (index, span) for index, span in enumerate(spans)}
            chunks, i = [], 0
            while i < len(text):
                if i in starts:
                    index, span = starts[i]
                    if index not in chosen:
                        chunks.append(span.group())
                    i = span.end()
                else:
                    chunks.append(text[i])
                    i += 1
            result = ''.join(chunks)
        elif operation == 'char_delete':
            result = ''.join(char for i, char in enumerate(text) if i not in chosen)
        else:
            chunks = list(text)
            for i in selected:
                replacement = protocol['replacement_map'][text[i].lower()]
                if replacement.lower() == text[i].lower():
                    raise ValueError('Replacement must change the selected character')
                chunks[i] = replacement.upper() if text[i].isupper() else replacement
            result = ''.join(chunks)
    if not result.strip():
        result = sentinel
    return result, {'eligible_units': len(population), 'changed_units': len(selected),
        'selected_original_positions': selected, 'changed': result != text,
        'realized_rate': len(selected)/len(population) if population else 0.0,
        'output_is_no_text': result == sentinel}
