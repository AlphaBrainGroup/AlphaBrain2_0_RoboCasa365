"""Shared 80D slots; each source must separately certify its physical meaning."""

MOBILE_START = 58
MOBILE_STOP = 62
STATE_FIELDS = {'base_pose': (58, 61), 'lift_height': (61, 62)}
ACTION_FIELDS = {'base_velocity': (58, 61), 'lift_velocity': (61, 62)}


def ego_protocol(components):
    """Planar motion is world-fixed, independent of the arm/camera frame."""
    return {
        'schema': 'canonical80.ego_mobile_base.v1',
        'components': list(components),
        'state_slots': {'base_pose': [58, 61], 'lift_height': [61, 62]},
        'action_slots': {'base_velocity': [58, 61], 'lift_velocity': [61, 62]},
        'state_fields': ['x', 'y', 'yaw', 'lift_displacement'],
        'action_fields': ['vx', 'vy', 'wz', 'lift_velocity'],
        'coordinate_frame': 'h2r_planar; +x=+X_W, +y=-Z_W, yaw=+Y_W',
        'linear_velocity_frame': 'fixed world planar axes, not rotating chassis axes',
        'origin_policy': 'zero displacement at reference placement',
        'yaw_semantics': 'continuous radians about +Y_W, relative to initial camera heading',
        'state_units': ['m', 'm', 'rad', 'm'],
        'action_units': ['m/s', 'm/s', 'rad/s', 'm/s'],
        'action_semantics': 'velocity from t to t+1 in execution seconds',
        'source': 'h2r_camera_motion_conversion',
    }
