"""Statistical schema and unchanged numerical field policy for inference."""
import hashlib
import json
import numpy as np
from data_engine.shared.contracts.robocasa_camera import NATIVE_IDENTITY_COLUMNS, NATIVE_VECTORS_SCHEMA
SCHEMA = 'data_engine.quantile_normalization.v1'
CLIP = 1.5
EXTRA_FIELDS = {'eef_pose': (2, 9), 'joint_delta': (2, 7)}

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()

def field_policy(domain, shape, *, canonical_schema=None):
    """0=quantile, 1=identity, 2=empirical/declared gripper range."""
    policy = np.zeros(shape, dtype=np.int8)
    if domain in ('state', 'action'):
        if tuple(shape) != (80,):
            raise ValueError('Canonical normalization requires 80 dimensions')
        if canonical_schema == NATIVE_VECTORS_SCHEMA:
            policy[list(NATIVE_IDENTITY_COLUMNS[domain])] = 1
        else:
            policy[[16, 45]] = 2
            if domain == 'state':
                policy[10:16] = policy[39:45] = 1
    elif domain == 'eef_pose':
        policy[:, 3:] = 1
    elif domain != 'joint_delta':
        raise ValueError(f'Unsupported normalization domain: {domain}')
    return policy
