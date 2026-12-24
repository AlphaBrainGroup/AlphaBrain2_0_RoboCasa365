"""Frozen quantile transforms for released policy inference."""
import json
from pathlib import Path
import numpy as np
from .schema import CLIP, EXTRA_FIELDS, SCHEMA, digest, field_policy
from .provenance import compact_selection, export_selection
from data_engine.shared.contracts.robocasa_camera import (
    ACTION_WIDTH as ROBOCASA_ACTION_WIDTH, NATIVE_IDENTITY_COLUMNS, NATIVE_VECTORS_SCHEMA,
    STATE_WIDTH as ROBOCASA_STATE_WIDTH,
)

class QuantileNormalizer:
    """q01 -> -1, q99 -> +1, then clip to [-1.5, 1.5]. Masks never change.

    Rotation6D is left intact. RoboCasa native quaternions and discrete commands
    also pass through unchanged. Canonical grippers use stored min/max or explicit bounds.
    True constants map to zero. Missing/unseen valid dimensions fail explicitly.
    """

    def __init__(self, document):
        if document.get('schema') != SCHEMA or document.get('clip') != [-CLIP, CLIP]:
            raise ValueError('Unsupported normalization schema or clip (expected [-1.5, 1.5])')
        if document.get('fit_split') != 'train':
            raise ValueError('Normalization statistics must be fitted on the train split')
        if type(document.get('horizon')) is not int or document['horizon'] <= 0:
            raise ValueError('Invalid normalization horizon')
        self._document = dict(document)
        if 'selection' in document:
            self._document['selection'] = compact_selection(document['selection'])
        self.stats_id = digest(self._document)
        self._parameters = {}
        if not document.get('groups'):
            raise ValueError('No normalization groups')
        fallback = document.get('degenerate_quantile_policy', 'error')
        if fallback not in ('error', 'empirical_minmax'):
            raise ValueError('Unsupported degenerate quantile policy')
        for key, group in document['groups'].items():
            if digest(group['identity']) != key:
                raise ValueError('Normalization group identity mismatch')
            fields = group['fields']
            identity_bounds = group.get('declared_identity_bounds', {})
            if not isinstance(identity_bounds, dict) or set(identity_bounds) - set(fields):
                raise ValueError('Declared identity bounds must name existing fields')
            gripper_policy = group['identity'].get('gripper_normalization')
            if gripper_policy not in (None, 'separate_state_action'):
                raise ValueError('Unsupported gripper normalization policy')
            if not {'state', 'action'} <= fields.keys():
                raise ValueError('Missing state/action normalization statistics')
            for domain, stat in fields.items():
                shape = (80,) if domain in ('state', 'action') else EXTRA_FIELDS.get(domain)
                if shape is None:
                    raise ValueError(f'Unknown normalization field: {domain}')
                arrays = {name: np.asarray(stat[name]) for name in
                          ('count', 'min', 'max', 'q01', 'q99', 'lower', 'upper')}
                if any(v.shape != shape or not np.isfinite(v).all() for v in arrays.values()):
                    raise ValueError(f'Invalid normalization statistics: {domain}')
                c, lo, hi = arrays['count'], arrays['lower'], arrays['upper']
                if (c < 0).any() or (c != np.floor(c)).any() or (hi < lo).any():
                    raise ValueError(f'Invalid normalization bounds/counts: {domain}')
                active = c > 0
                if gripper_policy == 'separate_state_action' and domain in ('state', 'action'):
                    for dim in (16, 45):
                        if active[dim] and (lo[dim] != arrays['min'][dim] or hi[dim] != arrays['max'][dim]):
                            raise ValueError('Separate state/action grippers require per-field empirical ranges')
                if np.any(active & ((arrays['min'] > arrays['q01']) |
                                    (arrays['q01'] > arrays['q99']) |
                                    (arrays['q99'] > arrays['max']))):
                    raise ValueError(f'Unordered quantiles: {domain}')
                schema = group['identity'].get('canonical_schema')
                policy = field_policy(domain, shape, canonical_schema=schema)
                if schema == NATIVE_VECTORS_SCHEMA and domain in ('state', 'action'):
                    width = ROBOCASA_STATE_WIDTH if domain == 'state' else ROBOCASA_ACTION_WIDTH
                    identity_slots = active & (policy == 1)
                    if (active[width:].any()
                            or np.any(identity_slots & ((lo != -1) | (hi != 1)))):
                        raise ValueError('RoboCasa native statistics require identity bounds and inactive padding')
                indices = identity_bounds.get(domain, [])
                if (not isinstance(indices, list) or any(type(index) is not int for index in indices)
                        or len(indices) != len(set(indices))
                        or any(index < 0 or index >= policy.size for index in indices)
                        or any(policy.flat[index] != 1 for index in indices)):
                    raise ValueError('Declared diagnostic bounds are allowed only on identity rotation6d dimensions')
                if any(arrays[name].flat[index] != value for index in indices for name, value in (
                        ('min', -1), ('q01', -1), ('lower', -1), ('max', 1), ('q99', 1), ('upper', 1))):
                    raise ValueError('Declared rotation6d diagnostic bounds must be [-1,1]')
                quantile = active & (policy == 0)
                # Rare motion can occupy less than 1% of a stationary population.
                # Keep its exact quantiles, but require an explicit frozen policy
                # before using observed min/max to avoid a zero/subnormal divisor.
                degenerate = (quantile & (arrays['min'] != arrays['max'])
                              & ((arrays['q99'] - arrays['q01']) < np.finfo(np.float32).tiny))
                use_range = degenerate if fallback == 'empirical_minmax' else np.zeros(shape, bool)
                if np.any(use_range & ((lo != arrays['min']) | (hi != arrays['max']))):
                    raise ValueError('Degenerate quantile fallback must use empirical min/max')
                if np.any(quantile & ~use_range & ((lo != arrays['q01']) | (hi != arrays['q99']))):
                    raise ValueError('Quantile bounds must equal q01/q99; alpha is not a scale')
                constant = active & (hi == lo) & (policy != 1)
                if np.any(constant & (arrays['min'] != arrays['max'])):
                    raise ValueError(f'Zero quantile width with nonconstant values: {domain}')
                # Subtract in the statistics' float64 precision before casting.
                # Two close quantiles may round to the same float32 endpoint.
                self._parameters[key, domain] = (lo, hi - lo, active, constant, policy == 1)
        self._tensor_cache = {}

    @classmethod
    def from_file(cls, path):
        return cls(json.loads(Path(path).read_text()))

    @property
    def document(self):
        """JSON-compatible audit snapshot; episode lists are materialized on demand."""
        document = dict(self._document)
        if 'selection' in document:
            document['selection'] = export_selection(document['selection'])
        return document

    @property
    def horizon(self):
        return self._document['horizon']

    def __getstate__(self):
        return {**self.__dict__, '_tensor_cache': {}}

    def __setstate__(self, state):
        state = dict(state)
        if 'document' in state:  # Workers/checkpoints pickled before this local patch.
            document = dict(state.pop('document'))
            if 'selection' in document:
                document['selection'] = compact_selection(document['selection'])
            state['_document'] = document
        self.__dict__.update(state)

    def transform(self, values, mask, keys, domain, *, inverse=False):
        """Apply per-sample parameters to [B,...,*field_shape] on its device."""
        import torch

        if mask.dtype != torch.bool or mask.shape != values.shape or not values.is_floating_point():
            raise ValueError('Normalization expects floating values and matching boolean masks')
        if len(keys) != values.shape[0] or not torch.isfinite(values[mask]).all():
            raise ValueError('Nonfinite valid normalization input or batch identity mismatch')
        # Model predictions may be bf16/fp16. Do not round small physical bands
        # to zero when restoring metric actions; calculate at least in fp32.
        compute_dtype = torch.float64 if values.dtype == torch.float64 else torch.float32
        parameters = []
        for key in keys:
            cache_key = (key, domain, str(values.device), compute_dtype)
            if cache_key not in self._tensor_cache:
                if (key, domain) not in self._parameters:
                    raise ValueError(f'No fitted statistics for group/field {key}/{domain}')
                params = self._parameters[key, domain]
                self._tensor_cache[cache_key] = tuple(
                    torch.as_tensor(v, device=values.device, dtype=compute_dtype if i < 2 else torch.bool)
                    for i, v in enumerate(params)
                )
            parameters.append(self._tensor_cache[cache_key])
        stacked = [torch.stack([p[i] for p in parameters]) for i in range(5)]
        shape = stacked[0].shape[1:]
        if tuple(values.shape[-len(shape):]) != tuple(shape):
            raise ValueError('Normalization field shape mismatch')
        lo, span, active, constant, identity = [
            p.reshape((len(keys),) + (1,) * (values.ndim - p.ndim) + tuple(shape)) for p in stacked
        ]
        if (mask & ~active).any():
            raise ValueError('Valid dimension has no training statistics')
        safe = torch.where(mask, values, 0).to(compute_dtype)
        if not inverse and (mask & constant & ~torch.isclose(safe, lo, rtol=1e-5, atol=1e-8)).any():
            raise ValueError('Previously constant training dimension changed; refit statistics')
        width = torch.where(constant | identity | ~active, torch.ones_like(span), span)
        if inverse:
            output = (safe + 1) * 0.5 * width + lo
            output = torch.where(constant, lo, output)
        else:
            output = (2 * (safe - lo) / width - 1).clamp(-CLIP, CLIP)
            output = torch.where(constant, 0, output)
        output = torch.where(identity, safe, output)
        return torch.where(mask, output, 0)
