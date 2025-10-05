"""
songs.json
----------
Sample dataset for our Spotify-like music recommender system.

Each song entry contains:
  - "id": unique numeric ID
  - "title" / "artist" / "genre": basic song metadata
  - "plays": simulated number of user plays (used for popularity-based recommendations)
  - "features": 13-dimensional audio feature vector
      → extracted from sample Spotify audio analysis attributes 
        (like danceability, energy, tempo, valence, etc.)

This module provides helper functions to:
  - Load Song objects from the JSON dataset
  - Build quick lookup dictionaries (song_id → Song)
  - Pretty-print brief song information
"""

import json
from typing import List, Dict
from src.song import Song


def load_songs_from_json(path: str) -> List[Song]:
    """Load list of Song objects from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [Song.from_dict(d) for d in data]


def songs_by_id(songs: List[Song]) -> Dict[int, Song]:
    """Return a mapping song_id -> Song."""
    return {s.id: s for s in songs}

def print_song_brief(song: Song) -> None:
    """Print a brief summary of a song."""
    print(f"[{song.id}] {song.title} — {song.artist} ({song.genre}) plays={song.plays}")