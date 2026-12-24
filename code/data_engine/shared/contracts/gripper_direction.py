"""Direction policy for the 80D gripper action slot."""

ACTION_OPEN_POSITIVE = 'gripper_action_open_positive'


def action_direction(gripper_action_open_positive=False):
    """Validate the source option and name the direction of mapped actions.

    The recorded simulator command is close-positive. Preserve it by default;
    explicit opt-in negates it to align increasing actions with state opening.
    """
    if type(gripper_action_open_positive) is not bool:
        raise ValueError(f'{ACTION_OPEN_POSITIVE} must be a boolean')
    return 'open_positive' if gripper_action_open_positive else 'close_positive'
