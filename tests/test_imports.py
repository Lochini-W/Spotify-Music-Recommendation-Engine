# tests/test_imports.py
import importlib

def test_modules_and_names_exist():
    # Try to import the modules used in your CLI
    modules = ["src.recommender", "src.song", "src.utils"]
    for m in modules:
        module = importlib.import_module(m)
        assert module is not None, f"Failed to import {m}"

    recommender = importlib.import_module("src.recommender")
    # these class names are expected by your CLI/main.py
    expected = ("BruteForceContent", "PopularityRecommender", "GenreRecommender", "HybridRecommender")
    for cls in expected:
        assert hasattr(recommender, cls), f"{cls} not found in src.recommender"

    utils = importlib.import_module("src.utils")
    assert hasattr(utils, "load_songs_from_json"), "load_songs_from_json not found in src.utils"
