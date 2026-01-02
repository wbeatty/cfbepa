"""Database module for storing and querying EPA data."""

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any

import pandas as pd


class EPADatabase:
    """SQLite database for storing EPA calculations and summaries."""

    def __init__(self, db_path: str = "epa_data.db"):
        """
        Initialize the database connection.

        Args:
            db_path: Path to the SQLite database file
        """
        self.db_path = Path(db_path)
        self.conn: Optional[sqlite3.Connection] = None
        self._connect()
        self._create_tables()

    def _connect(self) -> None:
        """Establish database connection."""
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        # Enable foreign keys
        self.conn.execute("PRAGMA foreign_keys = ON")

    def _create_tables(self) -> None:
        """Create database tables if they don't exist."""
        cursor = self.conn.cursor()

        # Model metadata table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                training_seasons TEXT NOT NULL,
                trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                train_rmse REAL,
                train_r2 REAL,
                val_rmse REAL,
                val_r2 REAL,
                model_path TEXT,
                notes TEXT
            )
        """)

        # Play-by-play EPA table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS plays (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                play_id INTEGER,
                season INTEGER NOT NULL,
                week INTEGER,
                posteam TEXT,
                defteam TEXT,
                down INTEGER,
                ydstogo INTEGER,
                yardline_100 INTEGER,
                play_type TEXT,
                yards_gained INTEGER,
                passer_player_name TEXT,
                rusher_player_name TEXT,
                receiver_player_name TEXT,
                ep_before REAL,
                ep_after REAL,
                epa REAL,
                touchdown INTEGER,
                interception INTEGER,
                fumble_lost INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                model_id INTEGER,
                FOREIGN KEY (model_id) REFERENCES models(id)
            )
        """)

        # Player summary table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS player_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_name TEXT NOT NULL,
                season INTEGER NOT NULL,
                position TEXT,
                plays INTEGER,
                total_epa REAL,
                mean_epa REAL,
                median_epa REAL,
                success_rate REAL,
                positive_plays INTEGER,
                negative_plays INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                model_id INTEGER,
                UNIQUE(player_name, season, position, model_id),
                FOREIGN KEY (model_id) REFERENCES models(id)
            )
        """)

        # Team summary table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS team_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                team TEXT NOT NULL,
                season INTEGER NOT NULL,
                off_plays INTEGER,
                off_total_epa REAL,
                off_mean_epa REAL,
                def_plays INTEGER,
                def_total_epa REAL,
                def_mean_epa REAL,
                net_epa REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                model_id INTEGER,
                UNIQUE(team, season, model_id),
                FOREIGN KEY (model_id) REFERENCES models(id)
            )
        """)

        # Create indexes for common queries
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_plays_season ON plays(season)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_plays_posteam ON plays(posteam)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_plays_passer ON plays(passer_player_name)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_plays_game ON plays(game_id)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_player_stats_season ON player_stats(season)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_team_stats_season ON team_stats(season)")

        self.conn.commit()

    def save_model_metadata(
        self,
        name: str,
        training_seasons: List[int],
        metrics: Dict[str, float],
        model_path: str,
        notes: str = None,
    ) -> int:
        """
        Save model training metadata.

        Args:
            name: Model name/identifier
            training_seasons: List of seasons used for training
            metrics: Training metrics dict (train_rmse, val_rmse, etc.)
            model_path: Path to saved model file
            notes: Optional notes about the model

        Returns:
            Model ID
        """
        cursor = self.conn.cursor()
        cursor.execute(
            """
            INSERT INTO models (name, training_seasons, train_rmse, train_r2, val_rmse, val_r2, model_path, notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                name,
                ",".join(map(str, training_seasons)),
                metrics.get("train_rmse"),
                metrics.get("train_r2"),
                metrics.get("val_rmse"),
                metrics.get("val_r2"),
                model_path,
                notes,
            ),
        )
        self.conn.commit()
        return cursor.lastrowid

    def save_plays(
        self, df: pd.DataFrame, season: int, model_id: Optional[int] = None
    ) -> int:
        """
        Save play-by-play EPA data.

        Args:
            df: DataFrame with EPA calculated
            season: NFL season
            model_id: ID of the model used for calculation

        Returns:
            Number of rows inserted
        """
        # Select relevant columns
        columns_to_save = [
            "game_id", "play_id", "week", "posteam", "defteam",
            "down", "ydstogo", "yardline_100", "play_type", "yards_gained",
            "passer_player_name", "rusher_player_name", "receiver_player_name",
            "ep_before", "ep_after", "epa", "touchdown", "interception", "fumble_lost"
        ]

        # Filter to available columns
        available_cols = [c for c in columns_to_save if c in df.columns]
        save_df = df[available_cols].copy()
        save_df["season"] = season
        save_df["model_id"] = model_id

        # Clean string columns
        string_cols = ["passer_player_name", "rusher_player_name", "receiver_player_name", 
                       "posteam", "defteam", "game_id", "play_type"]
        for col in string_cols:
            if col in save_df.columns:
                save_df[col] = save_df[col].fillna("").astype(str).str.strip()

        # Insert data
        save_df.to_sql("plays", self.conn, if_exists="append", index=False)
        
        rows_inserted = len(save_df)
        print(f"Saved {rows_inserted:,} plays to database")
        return rows_inserted

    def save_player_stats(
        self,
        df: pd.DataFrame,
        season: int,
        position: str,
        model_id: Optional[int] = None,
    ) -> int:
        """
        Save player statistics.

        Args:
            df: Player summary DataFrame
            season: NFL season
            position: Position type (qb, rb, wr, te)
            model_id: ID of the model used

        Returns:
            Number of rows inserted
        """
        # Rename columns to match database schema
        save_df = df.rename(columns={
            df.columns[0]: "player_name",  # First column is player name
            "plays": "plays",
            "total_epa": "total_epa",
            "mean_epa": "mean_epa",
            "median_epa": "median_epa",
            "success_rate": "success_rate",
            "positive_plays": "positive_plays",
            "negative_plays": "negative_plays",
        }).copy()

        save_df["season"] = season
        save_df["position"] = position.upper()
        save_df["model_id"] = model_id

        # Select only needed columns
        cols = ["player_name", "season", "position", "plays", "total_epa", 
                "mean_epa", "median_epa", "success_rate", "positive_plays", 
                "negative_plays", "model_id"]
        save_df = save_df[[c for c in cols if c in save_df.columns]]

        # Use INSERT OR REPLACE for upsert behavior
        cursor = self.conn.cursor()
        for _, row in save_df.iterrows():
            cursor.execute(
                """
                INSERT OR REPLACE INTO player_stats 
                (player_name, season, position, plays, total_epa, mean_epa, 
                 median_epa, success_rate, positive_plays, negative_plays, model_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.get("player_name"),
                    row.get("season"),
                    row.get("position"),
                    row.get("plays"),
                    row.get("total_epa"),
                    row.get("mean_epa"),
                    row.get("median_epa"),
                    row.get("success_rate"),
                    row.get("positive_plays"),
                    row.get("negative_plays"),
                    row.get("model_id"),
                ),
            )
        self.conn.commit()
        
        print(f"Saved {len(save_df)} player stats to database")
        return len(save_df)

    def save_team_stats(
        self, df: pd.DataFrame, season: int, model_id: Optional[int] = None
    ) -> int:
        """
        Save team statistics.

        Args:
            df: Team summary DataFrame
            season: NFL season
            model_id: ID of the model used

        Returns:
            Number of rows inserted
        """
        save_df = df.copy()
        save_df["season"] = season
        save_df["model_id"] = model_id

        # Use INSERT OR REPLACE for upsert behavior
        cursor = self.conn.cursor()
        for _, row in save_df.iterrows():
            cursor.execute(
                """
                INSERT OR REPLACE INTO team_stats 
                (team, season, off_plays, off_total_epa, off_mean_epa,
                 def_plays, def_total_epa, def_mean_epa, net_epa, model_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.get("team"),
                    row.get("season"),
                    row.get("off_plays"),
                    row.get("off_total_epa"),
                    row.get("off_mean_epa"),
                    row.get("def_plays"),
                    row.get("def_total_epa"),
                    row.get("def_mean_epa"),
                    row.get("net_epa"),
                    row.get("model_id"),
                ),
            )
        self.conn.commit()
        
        print(f"Saved {len(save_df)} team stats to database")
        return len(save_df)

    def query(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        """
        Execute a SQL query and return results as DataFrame.

        Args:
            sql: SQL query string
            params: Query parameters

        Returns:
            DataFrame with query results
        """
        return pd.read_sql_query(sql, self.conn, params=params)

    def get_player_epa(
        self,
        player_name: str,
        season: Optional[int] = None,
        position: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Get EPA stats for a player.

        Args:
            player_name: Player name (partial match supported)
            season: Optional season filter
            position: Optional position filter

        Returns:
            DataFrame with player stats
        """
        sql = "SELECT * FROM player_stats WHERE player_name LIKE ?"
        params = [f"%{player_name}%"]

        if season:
            sql += " AND season = ?"
            params.append(season)

        if position:
            sql += " AND position = ?"
            params.append(position.upper())

        sql += " ORDER BY total_epa DESC"
        return self.query(sql, tuple(params))

    def get_team_epa(self, team: Optional[str] = None, season: Optional[int] = None) -> pd.DataFrame:
        """
        Get EPA stats for teams.

        Args:
            team: Optional team abbreviation filter
            season: Optional season filter

        Returns:
            DataFrame with team stats
        """
        sql = "SELECT * FROM team_stats WHERE 1=1"
        params = []

        if team:
            sql += " AND team = ?"
            params.append(team.upper())

        if season:
            sql += " AND season = ?"
            params.append(season)

        sql += " ORDER BY net_epa DESC"
        return self.query(sql, tuple(params))

    def get_plays(
        self,
        season: Optional[int] = None,
        team: Optional[str] = None,
        player: Optional[str] = None,
        play_type: Optional[str] = None,
        min_epa: Optional[float] = None,
        max_epa: Optional[float] = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        """
        Query plays with filters.

        Args:
            season: Season filter
            team: Team filter (possession team)
            player: Player name filter (any position)
            play_type: Play type filter (pass, run, etc.)
            min_epa: Minimum EPA filter
            max_epa: Maximum EPA filter
            limit: Maximum rows to return

        Returns:
            DataFrame with matching plays
        """
        sql = "SELECT * FROM plays WHERE 1=1"
        params = []

        if season:
            sql += " AND season = ?"
            params.append(season)

        if team:
            sql += " AND posteam = ?"
            params.append(team.upper())

        if player:
            sql += """ AND (
                passer_player_name LIKE ? OR 
                rusher_player_name LIKE ? OR 
                receiver_player_name LIKE ?
            )"""
            params.extend([f"%{player}%"] * 3)

        if play_type:
            sql += " AND play_type = ?"
            params.append(play_type)

        if min_epa is not None:
            sql += " AND epa >= ?"
            params.append(min_epa)

        if max_epa is not None:
            sql += " AND epa <= ?"
            params.append(max_epa)

        sql += f" ORDER BY epa DESC LIMIT {limit}"
        return self.query(sql, tuple(params))

    def get_models(self) -> pd.DataFrame:
        """Get all saved model metadata."""
        return self.query("SELECT * FROM models ORDER BY trained_at DESC")

    def get_seasons(self) -> List[int]:
        """Get list of seasons with data."""
        result = self.query("SELECT DISTINCT season FROM plays ORDER BY season")
        return result["season"].tolist()

    def get_stats_summary(self) -> Dict[str, Any]:
        """Get database statistics summary."""
        stats = {}
        stats["total_plays"] = self.query("SELECT COUNT(*) as cnt FROM plays")["cnt"].iloc[0]
        stats["total_players"] = self.query("SELECT COUNT(DISTINCT player_name) as cnt FROM player_stats")["cnt"].iloc[0]
        stats["total_teams"] = self.query("SELECT COUNT(DISTINCT team) as cnt FROM team_stats")["cnt"].iloc[0]
        stats["seasons"] = self.get_seasons()
        stats["models"] = self.query("SELECT COUNT(*) as cnt FROM models")["cnt"].iloc[0]
        return stats

    def close(self) -> None:
        """Close the database connection."""
        if self.conn:
            self.conn.close()
            self.conn = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

