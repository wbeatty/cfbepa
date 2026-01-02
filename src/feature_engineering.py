"""Feature engineering module for EPA model."""

from typing import List, Tuple

import numpy as np
import pandas as pd


class FeatureEngineer:
    """Create features and target variables for EPA model training."""

    # Score values for next score types (relative to possession team)
    SCORE_VALUES = {
        "Touchdown": 7,
        "Opp_Touchdown": -7,
        "Field_Goal": 3,
        "Opp_Field_Goal": -3,
        "Safety": -2,
        "Opp_Safety": 2,
        "No_Score": 0,
    }

    # Features used for expected points prediction
    FEATURE_COLUMNS = [
        "yardline_100",
        "down",
        "ydstogo",
        "half_seconds_remaining",
        "score_differential",
        "posteam_timeouts_remaining",
        "defteam_timeouts_remaining",
        "is_goal_to_go",
        "is_redzone",
        "log_ydstogo",
    ]

    def __init__(self):
        """Initialize the feature engineer."""
        pass

    def calculate_next_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the next score type and value for each play.

        The next score is determined by looking at what scoring event happens
        next in the same half, and whether it's by the possession team or opponent.

        Args:
            df: Play-by-play DataFrame

        Returns:
            DataFrame with next_score_type and next_score_value columns added
        """
        df = df.copy()

        # Initialize columns
        df["next_score_type"] = "No_Score"
        df["next_score_value"] = 0.0

        # Group by game and half to process scoring within each half
        for (game_id, half), group in df.groupby(["game_id", "game_half"]):
            group = group.sort_values("play_id")
            indices = group.index.tolist()

            # Find scoring plays in this half
            scoring_plays = []
            for idx in indices:
                row = df.loc[idx]

                # Check for touchdown
                if row.get("touchdown", 0) == 1:
                    scoring_team = row.get("td_team", row.get("posteam"))
                    scoring_plays.append((idx, "Touchdown", scoring_team))

                # Check for field goal
                elif row.get("field_goal_result") == "made":
                    scoring_plays.append((idx, "Field_Goal", row["posteam"]))

                # Check for safety
                elif row.get("safety", 0) == 1:
                    # Safety is scored by the defense
                    scoring_plays.append((idx, "Safety", row["defteam"]))

            # Assign next score to each play
            for i, play_idx in enumerate(indices):
                posteam = df.loc[play_idx, "posteam"]

                # Find the next scoring play after this one
                next_score = None
                for score_idx, score_type, scoring_team in scoring_plays:
                    if score_idx > play_idx:
                        next_score = (score_type, scoring_team)
                        break

                if next_score is None:
                    df.loc[play_idx, "next_score_type"] = "No_Score"
                    df.loc[play_idx, "next_score_value"] = 0.0
                else:
                    score_type, scoring_team = next_score

                    # Determine if it's by possession team or opponent
                    if scoring_team == posteam:
                        df.loc[play_idx, "next_score_type"] = score_type
                        df.loc[play_idx, "next_score_value"] = self.SCORE_VALUES[
                            score_type
                        ]
                    else:
                        opp_score_type = f"Opp_{score_type}"
                        df.loc[play_idx, "next_score_type"] = opp_score_type
                        df.loc[play_idx, "next_score_value"] = self.SCORE_VALUES[
                            opp_score_type
                        ]

        return df

    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create model features from play-by-play data.

        Args:
            df: Play-by-play DataFrame

        Returns:
            DataFrame with feature columns added
        """
        df = df.copy()

        # Ensure yardline_100 is numeric
        df["yardline_100"] = pd.to_numeric(df["yardline_100"], errors="coerce")

        # Ensure down is numeric (1-4)
        df["down"] = pd.to_numeric(df["down"], errors="coerce")

        # Yards to go
        df["ydstogo"] = pd.to_numeric(df["ydstogo"], errors="coerce")

        # Log of yards to go (helps with long distance situations)
        df["log_ydstogo"] = np.log1p(df["ydstogo"].clip(lower=0))

        # Score differential (possession team score - defense team score)
        if "score_differential" not in df.columns:
            df["score_differential"] = df.get("posteam_score", 0) - df.get(
                "defteam_score", 0
            )

        # Timeouts remaining
        if "posteam_timeouts_remaining" not in df.columns:
            df["posteam_timeouts_remaining"] = 3
        if "defteam_timeouts_remaining" not in df.columns:
            df["defteam_timeouts_remaining"] = 3

        # Fill missing timeout values
        df["posteam_timeouts_remaining"] = (
            df["posteam_timeouts_remaining"].fillna(3).astype(int)
        )
        df["defteam_timeouts_remaining"] = (
            df["defteam_timeouts_remaining"].fillna(3).astype(int)
        )

        # Goal to go indicator
        df["is_goal_to_go"] = (df["yardline_100"] <= df["ydstogo"]).astype(int)

        # Red zone indicator (inside 20 yard line)
        df["is_redzone"] = (df["yardline_100"] <= 20).astype(int)

        # Half seconds remaining
        df["half_seconds_remaining"] = pd.to_numeric(
            df["half_seconds_remaining"], errors="coerce"
        ).fillna(0)

        return df

    def prepare_training_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """
        Prepare data for model training.

        Args:
            df: Filtered play-by-play DataFrame

        Returns:
            Tuple of (feature matrix X, target vector y, full processed DataFrame)
        """
        # Calculate next score (target variable)
        print("Calculating next score for each play...")
        df = self.calculate_next_score(df)

        # Create features
        print("Creating features...")
        df = self.create_features(df)

        # Filter to plays with valid features and target
        df = df.dropna(subset=self.FEATURE_COLUMNS + ["next_score_value"])

        # Extract features and target
        X = df[self.FEATURE_COLUMNS].copy()
        y = df["next_score_value"].copy()

        print(f"Prepared {len(X):,} samples for training")
        print(f"Feature columns: {self.FEATURE_COLUMNS}")
        print(f"Target distribution:\n{y.value_counts().sort_index()}")

        return X, y, df

    def prepare_prediction_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Prepare data for EPA prediction (no target needed).

        Args:
            df: Play-by-play DataFrame

        Returns:
            Tuple of (feature matrix X, processed DataFrame)
        """
        # Create features
        df = self.create_features(df)

        # Filter to plays with valid features
        valid_mask = df[self.FEATURE_COLUMNS].notna().all(axis=1)
        df = df[valid_mask].copy()

        X = df[self.FEATURE_COLUMNS].copy()

        return X, df

    def get_post_play_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate the game state after each play for EPA calculation.

        This creates the features needed to predict expected points
        AFTER the play has occurred.

        Args:
            df: Play-by-play DataFrame with original features

        Returns:
            DataFrame with post-play features
        """
        df = df.copy()

        # Post-play yardline (need to handle turnovers and scoring)
        # For simplicity, we'll calculate based on yards gained
        df["post_yardline_100"] = df["yardline_100"] - df.get("yards_gained", 0)

        # Clamp to valid range
        df["post_yardline_100"] = df["post_yardline_100"].clip(0, 100)

        # Post-play down and distance
        # This is complex because of first downs, turnovers, etc.
        # We'll use the actual next play's state when available
        df["post_down"] = df["down"].shift(-1)
        df["post_ydstogo"] = df["ydstogo"].shift(-1)

        # For last play of drives, use default values
        df["post_down"] = df["post_down"].fillna(1)
        df["post_ydstogo"] = df["post_ydstogo"].fillna(10)

        # Time remaining decreases
        df["post_half_seconds_remaining"] = df["half_seconds_remaining"] - df.get(
            "play_clock", 0
        )
        df["post_half_seconds_remaining"] = df["post_half_seconds_remaining"].clip(
            lower=0
        )

        # Build post-play feature DataFrame
        post_features = pd.DataFrame(
            {
                "yardline_100": df["post_yardline_100"],
                "down": df["post_down"],
                "ydstogo": df["post_ydstogo"],
                "half_seconds_remaining": df["post_half_seconds_remaining"],
                "score_differential": df["score_differential"],
                "posteam_timeouts_remaining": df["posteam_timeouts_remaining"],
                "defteam_timeouts_remaining": df["defteam_timeouts_remaining"],
                "is_goal_to_go": (df["post_yardline_100"] <= df["post_ydstogo"]).astype(
                    int
                ),
                "is_redzone": (df["post_yardline_100"] <= 20).astype(int),
                "log_ydstogo": np.log1p(df["post_ydstogo"].clip(lower=0)),
            }
        )

        return post_features

