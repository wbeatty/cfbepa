"""Data loader module for fetching and caching NFL play-by-play data."""

import os
from pathlib import Path
from typing import List, Optional

import nfl_data_py as nfl
import pandas as pd


class NFLDataLoader:
    """Load and cache NFL play-by-play data using nfl_data_py."""

    def __init__(self, cache_dir: Optional[str] = None):
        """
        Initialize the data loader.

        Args:
            cache_dir: Directory to cache downloaded data. Defaults to ./data/cache
        """
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / "data" / "cache"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, seasons: List[int]) -> Path:
        """Get the cache file path for given seasons."""
        seasons_str = "_".join(map(str, sorted(seasons)))
        return self.cache_dir / f"pbp_{seasons_str}.parquet"

    def load_pbp_data(
        self, seasons: List[int], use_cache: bool = True, force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        Load play-by-play data for specified seasons.

        Args:
            seasons: List of seasons to load (e.g., [2020, 2021, 2022])
            use_cache: Whether to use cached data if available
            force_refresh: Force re-download even if cache exists

        Returns:
            DataFrame with play-by-play data
        """
        cache_path = self._get_cache_path(seasons)

        # Check cache first
        if use_cache and not force_refresh and cache_path.exists():
            print(f"Loading cached data from {cache_path}")
            return pd.read_parquet(cache_path)

        # Download fresh data
        print(f"Downloading play-by-play data for seasons: {seasons}")
        pbp_data = nfl.import_pbp_data(seasons)

        # Cache the data
        if use_cache:
            print(f"Caching data to {cache_path}")
            pbp_data.to_parquet(cache_path, index=False)

        return pbp_data

    def filter_plays(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter to relevant plays for EPA modeling.

        Excludes:
        - Kickoffs
        - Extra points
        - Two-point conversions
        - Plays with missing critical data
        - Penalties that nullified the play

        Args:
            df: Raw play-by-play DataFrame

        Returns:
            Filtered DataFrame with relevant plays only
        """
        # Start with a copy
        filtered = df.copy()

        # Keep only regular plays (run, pass, field goal attempts, punts)
        valid_play_types = ["run", "pass", "field_goal", "punt", "qb_kneel", "qb_spike"]
        filtered = filtered[filtered["play_type"].isin(valid_play_types)]

        # Remove plays with missing critical fields
        critical_fields = [
            "yardline_100",
            "down",
            "ydstogo",
            "posteam",
            "defteam",
            "half_seconds_remaining",
        ]
        for field in critical_fields:
            filtered = filtered[filtered[field].notna()]

        # Remove two-point conversion attempts
        if "two_point_attempt" in filtered.columns:
            filtered = filtered[filtered["two_point_attempt"] != 1]

        # Remove extra point attempts
        if "extra_point_attempt" in filtered.columns:
            filtered = filtered[filtered["extra_point_attempt"] != 1]

        # Reset index
        filtered = filtered.reset_index(drop=True)

        print(f"Filtered from {len(df):,} to {len(filtered):,} plays")

        return filtered

    def get_training_data(
        self, seasons: List[int], use_cache: bool = True, force_refresh: bool = False
    ) -> pd.DataFrame:
        """
        Load and filter play-by-play data for model training.

        Args:
            seasons: List of seasons to load
            use_cache: Whether to use cached data
            force_refresh: Force re-download

        Returns:
            Filtered DataFrame ready for feature engineering
        """
        pbp_data = self.load_pbp_data(
            seasons, use_cache=use_cache, force_refresh=force_refresh
        )
        return self.filter_plays(pbp_data)

def main():
    loader = NFLDataLoader()
    df = loader.get_training_data([2024])
    print(df.head())

if __name__ == "__main__":
    main()