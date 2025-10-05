# src/recommender.py
"""
recommender.py — Core recommendation strategies for the music recommender system.

Implements four baseline algorithms:
- BruteForceContent: content-based (cosine similarity)
- PopularityRecommender: rank by play count
- GenreRecommender: recommend by genre buckets
- HybridRecommender: weighted combo of content + popularity

All recommenders operate on the Song model (defined in song.py) and use
NumPy for efficient vectorized computation.
"""

from typing import List, Tuple, Dict, Optional
import numpy as np
from src.song import Song


def cosine_similarity_matrix(vecs: np.ndarray, qvec: np.ndarray) -> np.ndarray:
    """Compute cosine similarities between a query vector and all item vectors."""
    return vecs @ qvec  # (N, d) @ (d,) -> (N,)


class BruteForceContent:
    """Content-based recommender using pairwise cosine similarity."""

    def __init__(self, songs: List[Song]):
        """Initialize with precomputed normalized feature vectors for efficiency."""
        self.songs = songs
        self.id_to_idx: Dict[int, int] = {s.id: i for i, s in enumerate(songs)}
        self.features = np.vstack([s.feature_vector() for s in songs])
        self.ids = [s.id for s in songs]

    def query(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        exclude_id: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Return top-k most similar songs based on cosine similarity."""
        q = query_vec.ravel()
        sims = cosine_similarity_matrix(self.features, q)
        if exclude_id is not None and exclude_id in self.id_to_idx:
            sims[self.id_to_idx[exclude_id]] = -np.inf

        k = min(top_k, len(sims))
        if k == len(sims):
            idx_sorted = np.argsort(-sims)
        else:
            idx_part = np.argpartition(-sims, k - 1)[:k]
            idx_sorted = idx_part[np.argsort(-sims[idx_part])]

        return [(self.ids[i], float(sims[i])) for i in idx_sorted]


class PopularityRecommender:
    """Recommender that ranks songs purely by play count (global popularity)."""

    def __init__(self, songs: List[Song]):
        self.sorted_songs = sorted(songs, key=lambda s: s.plays, reverse=True)

    def top_k(self, top_k: int = 5) -> List[Tuple[int, int]]:
        """Return top-k songs by number of plays."""
        return [(s.id, s.plays) for s in self.sorted_songs[:top_k]]


class GenreRecommender:
    """Recommender that suggests songs from the same genre."""

    def __init__(self, songs: List[Song]):
        """Groups songs into genre-specific buckets for quick retrieval."""
        self.genre_buckets: Dict[str, List[int]] = {}
        self.song_map: Dict[int, Song] = {s.id: s for s in songs}
        for s in songs:
            self.genre_buckets.setdefault(s.genre, []).append(s.id)

    def top_by_genre(
        self, genre: str, songs_by_id: Dict[int, Song], top_k: int = 5
    ) -> List[int]:
        """Return top-k songs from the specified genre, ranked by plays."""
        ids = self.genre_buckets.get(genre, [])
        ids_sorted = sorted(ids, key=lambda i: songs_by_id[i].plays, reverse=True)
        return ids_sorted[:top_k]


class HybridRecommender:
    """Weighted hybrid recommender combining content and popularity signals."""

    def __init__(
        self,
        brute: BruteForceContent,
        popularity: PopularityRecommender,
        genre: GenreRecommender,
    ):
        self.brute = brute
        self.pop = popularity
        self.genre = genre

    def recommend(
        self,
        query_vec: np.ndarray,
        top_k: int = 5,
        weights=(0.7, 0.3),
        exclude_id: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Return weighted top-k recommendations combining similarity and popularity."""
        w_c, w_p = weights
        sims = cosine_similarity_matrix(self.brute.features, query_vec.ravel())

        if exclude_id is not None and exclude_id in self.brute.id_to_idx:
            sims[self.brute.id_to_idx[exclude_id]] = -np.inf

        # Normalize play counts to [0,1] range
        max_plays = max(s.plays for s in self.brute.songs) or 1
        pop_norm = np.array([s.plays / max_plays for s in self.brute.songs])

        # Weighted combination
        combined = w_c * sims + w_p * pop_norm

        k = min(top_k, len(combined))
        if k == len(combined):
            idx_sorted = np.argsort(-combined)
        else:
            idx_part = np.argpartition(-combined, k - 1)[:k]
            idx_sorted = idx_part[np.argsort(-combined[idx_part])]

        return [(self.brute.ids[i], float(combined[i])) for i in idx_sorted]
