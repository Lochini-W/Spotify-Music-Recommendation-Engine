# src/main.py
#!/usr/bin/env python3
"""
Command-Line Interface (CLI) for the mini music recommender prototype.

Usage examples:
  python src/main.py --data ../data/songs.json --list
  python src/main.py --data ../data/songs.json --recommend content --id 3 --top 5
  python src/main.py --data ../data/songs.json --recommend popularity --top 10
  python src/main.py --data ../data/songs.json --recommend genre --id 3 --top 5
  python src/main.py --data ../data/songs.json --recommend hybrid --id 3 --top 5 --weights 0.7,0.3
"""

import argparse
import sys
from typing import Tuple

from src.utils import load_songs_from_json, songs_by_id, print_song_brief
from src.recommender import (
    BruteForceContent,
    PopularityRecommender,
    GenreRecommender,
    HybridRecommender,
)


def parse_weights(s: str) -> Tuple[float, float]:
    """
    Parse a comma-separated string like '0.7,0.3' into a normalized (w_content, w_pop) tuple.

    If parsing fails or values are invalid, the function falls back to default weights (0.7, 0.3).
    This ensures the hybrid recommender always receives valid normalized weights.
    """
    try:
        parts = [float(x) for x in s.split(",")]
        if len(parts) != 2:
            raise ValueError

        total = sum(parts)
        if total == 0:
            return (0.7, 0.3)

        # Normalize weights to ensure they sum to 1
        return (parts[0] / total, parts[1] / total)

    except Exception:
        print("Warning: --weights parse failed, using default 0.7,0.3", file=sys.stderr)
        return (0.7, 0.3)


def main() -> None:
    """Main entry point for the recommender CLI."""

    # --- CLI argument parser setup ---
    parser = argparse.ArgumentParser(description="Mini recommender CLI")
    parser.add_argument("--data", type=str, required=True, help="Path to songs.json")
    parser.add_argument("--list", action="store_true", help="List all available songs")
    parser.add_argument(
        "--recommend",
        choices=["content", "popularity", "genre", "hybrid"],
        help="Recommendation method to use",
    )
    parser.add_argument("--id", type=int, help="Query song ID (required by some recommenders)")
    parser.add_argument("--top", type=int, default=5, help="Number of top results to return")
    parser.add_argument(
        "--weights",
        type=str,
        default="0.7,0.3",
        help="Hybrid weights: content,popularity (comma-separated)",
    )
    args = parser.parse_args()

    # --- Load and validate song dataset ---
    songs = load_songs_from_json(args.data)
    if not songs:
        print("No songs loaded; check your --data path", file=sys.stderr)
        return

    song_map = songs_by_id(songs)

    # --- Initialize all recommender modules ---
    brute = BruteForceContent(songs)
    pop = PopularityRecommender(songs)
    genre = GenreRecommender(songs)
    hybrid = HybridRecommender(brute, pop, genre)

    # --- Option 1: List all songs in the dataset ---
    if args.list:
        print("Songs:")
        for s in songs:
            print_song_brief(s)
        return

    # --- Option 2: Perform recommendations based on selected method ---
    if not args.recommend:
        parser.print_help()
        return

    top_k = args.top
    method = args.recommend

    # ------------------- CONTENT-BASED -------------------
    if method == "content":
        if args.id is None:
            print("Error: content requires --id <song_id>", file=sys.stderr)
            return

        qsong = song_map.get(args.id)
        if qsong is None:
            print(f"Error: song id {args.id} not found", file=sys.stderr)
            return

        # Extract feature vector of the query song and retrieve top-k similar items
        qvec = qsong.feature_vector()
        results = brute.query(qvec, top_k=top_k, exclude_id=args.id)

        print(f"Content-based recommendations for [{qsong.id}] {qsong.title}:")
        for sid, score in results:
            s = song_map[sid]
            print(f"  [{s.id}] {s.title} — {s.artist} ({s.genre}) plays={s.plays}  sim={score:.4f}")

    # ------------------- POPULARITY-BASED -------------------
    elif method == "popularity":
        # Retrieve the globally most-played songs
        results = pop.top_k(top_k)
        print(f"Top-{top_k} by popularity:")
        for sid, plays in results:
            s = song_map[sid]
            print(f"  [{s.id}] {s.title} — {s.artist} ({s.genre}) plays={plays}")

    # ------------------- GENRE-BASED -------------------
    elif method == "genre":
        if args.id is None:
            print("Error: genre requires --id <song_id>", file=sys.stderr)
            return

        qsong = song_map.get(args.id)
        if qsong is None:
            print(f"Error: song id {args.id} not found", file=sys.stderr)
            return

        # Retrieve top songs within the same genre bucket
        ids = genre.top_by_genre(qsong.genre, song_map, top_k)
        print(f"Genre-based (genre={qsong.genre}) recommendations for [{qsong.id}] {qsong.title}:")
        for sid in ids:
            s = song_map[sid]
            print(f"  [{s.id}] {s.title} — {s.artist} plays={s.plays}")

    # ------------------- HYBRID (CONTENT + POPULARITY) -------------------
    elif method == "hybrid":
        if args.id is None:
            print("Error: hybrid requires --id <song_id>", file=sys.stderr)
            return

        qsong = song_map.get(args.id)
        if qsong is None:
            print(f"Error: song id {args.id} not found", file=sys.stderr)
            return

        # Parse and normalize user-provided hybrid weights
        weights = parse_weights(args.weights)

        # Combine content similarity and popularity scores into final hybrid ranking
        qvec = qsong.feature_vector()
        results = hybrid.recommend(qvec, top_k=top_k, weights=weights, exclude_id=args.id)

        print(f"Hybrid recommendations for [{qsong.id}] {qsong.title} (weights content,pop = {weights}):")
        for sid, score in results:
            s = song_map[sid]
            print(f"  [{s.id}] {s.title} — {s.artist} ({s.genre}) plays={s.plays}  score={score:.4f}")


# --- Entry point guard ---
if __name__ == "__main__":
    main()
