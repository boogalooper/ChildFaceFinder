"""Search effort is independent of the acceptance threshold."""

SEARCH_MODES = {
    'Быстрый': dict(search_depth='fast', tile_enabled=False, tile_size=1400, tile_overlap=.18, tile_trigger_px=1600, rescue_detector_threshold=.12, rescue_max_candidates=40),
    'Стандартный': dict(search_depth='standard', tile_enabled=False, tile_size=1400, tile_overlap=.18, tile_trigger_px=1600, rescue_detector_threshold=.12, rescue_max_candidates=40),
    'Углублённый': dict(search_depth='deep', tile_enabled=True, tile_size=1400, tile_overlap=.20, tile_trigger_px=1600, rescue_detector_threshold=.10, rescue_max_candidates=80),
    'Максимальный': dict(search_depth='maximum', tile_enabled=True, tile_size=1000, tile_overlap=.24, tile_trigger_px=1200, rescue_detector_threshold=.08, rescue_max_candidates=120),
}


def saved_search_mode(saved):
    if 'search_profile' in saved:
        value = saved['search_profile']
        return value if isinstance(value, str) and value in SEARCH_MODES else 'Стандартный'
    # Old fast included all refinement stages. Keep those and its primary cache.
    return {'Быстрый': 'Стандартный', 'Улучшенный': 'Углублённый',
            'Максимальный': 'Максимальный'}.get(str(saved.get('search_mode', '')), 'Стандартный')


def search_limits(depth, photos):
    import math
    if depth == 'fast':
        return 0, 0, 0, 0
    if depth == 'maximum':
        return min(1536, max(320, math.ceil(photos * .80))), 8, min(512, max(48, math.ceil(photos * .40))), 4
    if depth == 'deep':
        return min(1024, max(240, math.ceil(photos * .50))), 6, min(256, max(32, math.ceil(photos * .20))), 3
    return min(512, max(160, math.ceil(photos * .30))), 4, min(128, max(16, math.ceil(photos * .10))), 2


def search_candidate_slack(depth):
    # This is only a work-selection limit, not a match acceptance threshold.
    return {'deep': .10, 'maximum': .14}.get(depth, .08)
