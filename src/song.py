# src/song.py
"""
song.py — Defines the Song data model for the music recommender system.

This module provides a structured representation of a single song record,
including its metadata (ID, title, artist, genre, play count) and numerical
feature vector for content-based recommendation tasks.
"""

from dataclasses import dataclass
from typing import List
import numpy as np


@dataclass
class Song:
    """
    Represents a single song with metadata and numerical features.

    Attributes:
        id (int): Unique identifier of the song.
        title (str): Song title.
        artist (str): Performing artist or band name.
        genre (str): Song genre or category label.
        plays (int): Number of times the song has been played (popularity metric).
        features (List[float]): Numerical feature list (e.g., audio descriptors or embeddings).
    """
    id: int
    title: str
    artist: str
    genre: str
    plays: int
    features: List[float]

    def feature_vector(self) -> np.ndarray:
        """Return a normalized numpy array of the features (unit-length).

        If the vector is all zeros, returns the zero vector (still an ndarray).
        """
        vec = np.asarray(self.features, dtype=float)
        norm = np.linalg.norm(vec)
        if norm == 0.0:
            return vec
        return vec / norm

    @staticmethod
    def from_dict(d: dict) -> "Song":
        return Song(
            id=int(d["id"]),
            title=str(d["title"]),
            artist=str(d["artist"]),
            genre=str(d["genre"]),
            plays=int(d.get("plays", 0)),
            features=list(d["features"]),
        )