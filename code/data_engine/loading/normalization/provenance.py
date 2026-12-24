"""Keep fitted episode IDs immutable without changing the statistics JSON identity."""
from copy import deepcopy


def compact_selection(selection):
    """Copy selection dictionaries, preserving order and sharing immutable ID tuples.

    Python's JSON encoder writes tuples as the same arrays as the original lists.
    Quantiles and masks are untouched; export with json.dump retains the original
    document schema and stats_id. No sort or episode selection takes place here.
    """
    if not isinstance(selection, dict):
        return selection
    result = dict(selection)
    if 'training_quality_contract' in result:
        result['training_quality_contract'] = deepcopy(result['training_quality_contract'])
    episodes = result.get('episodes')
    if isinstance(episodes, dict):
        result['episodes'] = {name: tuple(ids) if isinstance(ids, list) else ids
                              for name, ids in episodes.items()}
    sources = result.get('source_selections')
    if isinstance(sources, dict):
        result['source_selections'] = {name: compact_selection(value) for name, value in sources.items()}
    return result


def export_selection(selection):
    """Restore ordinary JSON lists only when a caller requests the audit document."""
    if not isinstance(selection, dict):
        return selection
    result = dict(selection)
    if 'training_quality_contract' in result:
        result['training_quality_contract'] = deepcopy(result['training_quality_contract'])
    episodes = result.get('episodes')
    if isinstance(episodes, dict):
        result['episodes'] = {name: list(ids) if isinstance(ids, tuple) else ids
                              for name, ids in episodes.items()}
    sources = result.get('source_selections')
    if isinstance(sources, dict):
        result['source_selections'] = {name: export_selection(value) for name, value in sources.items()}
    return result
