"""EPA Calculator module for computing Expected Points Added."""

from typing import Optional

import numpy as np
import pandas as pd

from .feature_engineering import FeatureEngineer
from .model import EPModel


class EPACalculator:
    """Calculate Expected Points Added for NFL plays."""

    # Score values for end-of-play scoring events
    TOUCHDOWN_EP = 7.0
    FIELD_GOAL_EP = 3.0
    SAFETY_EP = 2.0

    def __init__(self, model: EPModel, feature_engineer: Optional[FeatureEngineer] = None):
        """
        Initialize the EPA calculator.

        Args:
            model: Trained EPModel for expected points prediction
            feature_engineer: FeatureEngineer instance (creates one if not provided)
        """
        self.model = model
        self.feature_engineer = feature_engineer or FeatureEngineer()

    def calculate_pre_play_ep(self, df: pd.DataFrame) -> np.ndarray:
        """
        Calculate expected points before each play.

        Args:
            df: Play-by-play DataFrame with features

        Returns:
            Array of pre-play expected points
        """
        X, processed_df = self.feature_engineer.prepare_prediction_data(df)
        return self.model.predict(X)

    def calculate_epa(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate EPA for each play in the DataFrame.

        EPA = EP_after_play - EP_before_play

        For scoring plays, EP_after is the actual score value.
        For turnovers, EP_after is negated (opponent now has the ball).

        Args:
            df: Filtered play-by-play DataFrame

        Returns:
            DataFrame with 'ep_before', 'ep_after', and 'epa' columns added
        """
        df = df.copy()

        # Create features for pre-play state
        df = self.feature_engineer.create_features(df)

        # Get pre-play expected points
        X_pre, _ = self.feature_engineer.prepare_prediction_data(df)
        
        # Align indices
        valid_indices = X_pre.index
        df = df.loc[valid_indices].copy()
        
        ep_before = self.model.predict(X_pre)
        df["ep_before"] = ep_before

        # Calculate post-play expected points
        df["ep_after"] = self._calculate_post_play_ep(df)

        # EPA is the difference
        df["epa"] = df["ep_after"] - df["ep_before"]

        return df

    def _calculate_post_play_ep(self, df: pd.DataFrame) -> np.ndarray:
        """
        Calculate expected points after each play.

        Handles special cases:
        - Touchdowns: EP = 7 (or -7 for defensive TD)
        - Field goals: EP = 3 (or -3 for miss/block)
        - Safeties: EP = -2 (scored against possession team)
        - Turnovers: EP is negated
        - End of half: EP = 0

        Args:
            df: Play-by-play DataFrame

        Returns:
            Array of post-play expected points
        """
        ep_after = np.zeros(len(df))

        for i, (idx, row) in enumerate(df.iterrows()):
            # Check for touchdown
            if row.get("touchdown", 0) == 1:
                td_team = row.get("td_team", row.get("posteam"))
                if td_team == row["posteam"]:
                    ep_after[i] = self.TOUCHDOWN_EP
                else:
                    # Defensive/special teams TD
                    ep_after[i] = -self.TOUCHDOWN_EP
                continue

            # Check for field goal
            if row.get("field_goal_result") == "made":
                ep_after[i] = self.FIELD_GOAL_EP
                continue
            elif row.get("field_goal_result") in ["missed", "blocked"]:
                # Opponent gets ball at spot of kick
                ep_after[i] = self._predict_ep_for_opponent_possession(row)
                continue

            # Check for safety
            if row.get("safety", 0) == 1:
                ep_after[i] = -self.SAFETY_EP
                continue

            # Check for turnover
            if row.get("interception", 0) == 1 or row.get("fumble_lost", 0) == 1:
                ep_after[i] = self._predict_ep_for_opponent_possession(row)
                continue

            # Check for punt
            if row.get("play_type") == "punt":
                ep_after[i] = self._predict_ep_for_opponent_after_punt(row)
                continue

            # Check for end of half/game
            if row.get("half_seconds_remaining", 0) <= 0:
                ep_after[i] = 0.0
                continue

            # Regular play - predict EP for next play state
            ep_after[i] = self._predict_ep_for_next_play(row)

        return ep_after

    def _predict_ep_for_next_play(self, row: pd.Series) -> float:
        """Predict EP for the game state after a regular play."""
        yards_gained = row.get("yards_gained", 0) or 0
        new_yardline = row["yardline_100"] - yards_gained

        # Check if first down was achieved
        if yards_gained >= row["ydstogo"]:
            new_down = 1
            new_ydstogo = min(10, new_yardline)
        else:
            new_down = row["down"] + 1
            new_ydstogo = row["ydstogo"] - yards_gained

            # Turnover on downs
            if new_down > 4:
                return self._predict_opponent_ep(
                    yardline_100=100 - new_yardline,
                    half_seconds_remaining=max(0, row["half_seconds_remaining"] - 5),
                    score_differential=-row.get("score_differential", 0),
                )

        # Clamp values
        new_yardline = max(1, min(99, new_yardline))
        new_ydstogo = max(1, new_ydstogo)

        return self.model.predict_ep_for_situation(
            yardline_100=int(new_yardline),
            down=int(new_down),
            ydstogo=int(new_ydstogo),
            half_seconds_remaining=int(max(0, row["half_seconds_remaining"] - 5)),
            score_differential=int(row.get("score_differential", 0)),
            posteam_timeouts_remaining=int(row.get("posteam_timeouts_remaining", 3)),
            defteam_timeouts_remaining=int(row.get("defteam_timeouts_remaining", 3)),
        )

    def _predict_ep_for_opponent_possession(self, row: pd.Series) -> float:
        """Predict EP after turnover (opponent has ball)."""
        yards_gained = row.get("yards_gained", 0) or 0
        turnover_yardline = row["yardline_100"] - yards_gained

        # Opponent's yardline is 100 - our yardline
        opp_yardline = 100 - turnover_yardline
        opp_yardline = max(1, min(99, opp_yardline))

        # Negate because opponent now has the ball
        return -self._predict_opponent_ep(
            yardline_100=opp_yardline,
            half_seconds_remaining=max(0, row["half_seconds_remaining"] - 5),
            score_differential=-row.get("score_differential", 0),
        )

    def _predict_ep_for_opponent_after_punt(self, row: pd.Series) -> float:
        """Predict EP after a punt (opponent receives)."""
        kick_distance = row.get("kick_distance", 40) or 40
        return_yards = row.get("return_yards", 0) or 0

        # Opponent's starting position
        opp_yardline = row["yardline_100"] - kick_distance + return_yards
        opp_yardline = max(1, min(99, 100 - opp_yardline))

        # Handle touchback
        if opp_yardline > 80:
            opp_yardline = 75  # Touchback to 25-yard line

        return -self._predict_opponent_ep(
            yardline_100=opp_yardline,
            half_seconds_remaining=max(0, row["half_seconds_remaining"] - 5),
            score_differential=-row.get("score_differential", 0),
        )

    def _predict_opponent_ep(
        self,
        yardline_100: int,
        half_seconds_remaining: int,
        score_differential: int,
    ) -> float:
        """Predict EP for opponent's possession."""
        return self.model.predict_ep_for_situation(
            yardline_100=int(yardline_100),
            down=1,
            ydstogo=10,
            half_seconds_remaining=int(half_seconds_remaining),
            score_differential=int(score_differential),
            posteam_timeouts_remaining=3,
            defteam_timeouts_remaining=3,
        )

    def summarize_by_player(self, df: pd.DataFrame, player_column: str = "passer_player_name") -> pd.DataFrame:
        """
        Summarize EPA by player.

        Args:
            df: DataFrame with EPA calculated
            player_column: Column containing player names

        Returns:
            DataFrame with EPA statistics per player
        """
        if "epa" not in df.columns:
            raise ValueError("EPA not calculated. Call calculate_epa() first.")

        # Filter to plays with valid player
        player_df = df[df[player_column].notna()].copy()

        # Clean player names (strip whitespace to avoid duplicates)
        player_df[player_column] = player_df[player_column].str.strip()

        summary = player_df.groupby(player_column).agg(
            plays=("epa", "count"),
            total_epa=("epa", "sum"),
            mean_epa=("epa", "mean"),
            median_epa=("epa", "median"),
            std_epa=("epa", "std"),
            positive_plays=("epa", lambda x: (x > 0).sum()),
            negative_plays=("epa", lambda x: (x < 0).sum()),
        ).reset_index()

        summary["success_rate"] = summary["positive_plays"] / summary["plays"]
        summary = summary.sort_values("total_epa", ascending=False)

        return summary

    def summarize_by_team(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Summarize EPA by team.

        Args:
            df: DataFrame with EPA calculated

        Returns:
            DataFrame with EPA statistics per team
        """
        if "epa" not in df.columns:
            raise ValueError("EPA not calculated. Call calculate_epa() first.")

        # Clean team names
        df = df.copy()
        df["posteam"] = df["posteam"].str.strip()
        df["defteam"] = df["defteam"].str.strip()

        # Offensive EPA
        off_summary = df.groupby("posteam").agg(
            off_plays=("epa", "count"),
            off_total_epa=("epa", "sum"),
            off_mean_epa=("epa", "mean"),
        ).reset_index()
        off_summary = off_summary.rename(columns={"posteam": "team"})

        # Defensive EPA (negative of opponent's offensive EPA)
        def_summary = df.groupby("defteam").agg(
            def_plays=("epa", "count"),
            def_total_epa=("epa", lambda x: -x.sum()),  # Negate for defensive perspective
            def_mean_epa=("epa", lambda x: -x.mean()),
        ).reset_index()
        def_summary = def_summary.rename(columns={"defteam": "team"})

        # Merge offensive and defensive
        team_summary = off_summary.merge(def_summary, on="team", how="outer")
        team_summary["net_epa"] = team_summary["off_total_epa"] + team_summary["def_total_epa"]

        team_summary = team_summary.sort_values("net_epa", ascending=False)

        return team_summary

