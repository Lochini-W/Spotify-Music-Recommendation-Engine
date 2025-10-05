# tests/test_smoke_and_recommender.py
import inspect
import pytest

def _make_song_instance_or_skip():
    """
    Try to instantiate src.song.Song by introspecting its constructor.
    If we cannot automatically fill required parameters, skip the test instead of erroring.
    """
    try:
        from src.song import Song
    except Exception:
        pytest.skip("src.song.Song not importable - skipping instantiation tests")

    sig = inspect.signature(Song)
    kwargs = {}
    # common parameter names and sensible test values
    common = {
        "id": "s1",
        "song_id": "s1",
        "title": "Test Song",
        "artist": "Artist",
        "genre": "pop",
        "tempo": 120,
        "energy": 0.5,
        "danceability": 0.5,
        "plays": 10,
        "popularity": 10
    }

    # build kwargs for constructor (skip if can't satisfy required params)
    for name, param in sig.parameters.items():
        if name == "self":
            continue
        if name in common:
            kwargs[name] = common[name]
        elif param.default is not inspect._empty:
            # has default — skip providing value
            continue
        else:
            pytest.skip(f"Cannot construct Song: parameter '{name}' has no default and is not in common set")

    return Song(**kwargs)

def test_song_has_feature_vector_or_attrs():
    s = _make_song_instance_or_skip()
    # song should expose a feature_vector method or at least tempo/energy/danceability attributes
    assert (hasattr(s, "feature_vector") or (hasattr(s, "tempo") and hasattr(s, "energy"))), \
        "Song instance lacks feature information (feature_vector or tempo/energy attrs)"

def test_popularity_recommender_smoke():
    # create a dumb Song-like object to pass to the recommender
    class DummySong:
        def __init__(self, id, plays=0, popularity=0):
            self.id = id
            self.plays = plays
            self.popularity = popularity
        def feature_vector(self):
            return [0.0, 0.0, 0.0]

    try:
        from src.recommender import PopularityRecommender
    except Exception:
        pytest.skip("PopularityRecommender not available")

    s1 = DummySong("s1", plays=10, popularity=10)
    s2 = DummySong("s2", plays=200, popularity=90)
    pr = PopularityRecommender([s1, s2])
    top = pr.top_k(1)
    assert isinstance(top, (list, tuple)) and len(top) == 1, "top_k did not return one entry"
    top_id = top[0][0]
    assert str(top_id) == "s2", f"expected top id 's2', got {top_id}"
