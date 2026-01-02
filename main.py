"""Main entry point for NFL EPA Model."""

import argparse
import sys
from pathlib import Path
from typing import List

import pandas as pd

from src.data_loader import NFLDataLoader
from src.feature_engineering import FeatureEngineer
from src.model import EPModel
from src.epa_calculator import EPACalculator
from src.database import EPADatabase


DEFAULT_MODEL_PATH = Path("models/ep_model.joblib")
DEFAULT_DB_PATH = "epa_data.db"


def cfb(
    seasons: List[int],
) -> None:
    """
    Test CFB data loader.
    """
    print(f"\n{'='*60}")
    print(f"Testing CFB Data Loader for seasons: {seasons}")
    print(f"{'='*60}\n")

def train(
    seasons: List[int],
    model_path: str = str(DEFAULT_MODEL_PATH),
    cross_validate: bool = True,
    verbose: bool = True,
    db_path: str = None,
) -> None:
    """
    Train an Expected Points model.

    Args:
        seasons: List of NFL seasons to use for training
        model_path: Path to save the trained model
        cross_validate: Whether to perform cross-validation
        verbose: Print progress information
        db_path: Path to database for saving model metadata
    """
    print(f"\n{'='*60}")
    print("NFL Expected Points Model Training")
    print(f"{'='*60}\n")
    print(f"Training seasons: {seasons}")

    # Load data
    print("\n--- Loading Data ---")
    loader = NFLDataLoader()
    df = loader.get_training_data(seasons)

    # Prepare features
    print("\n--- Feature Engineering ---")
    engineer = FeatureEngineer()
    X, y, processed_df = engineer.prepare_training_data(df)

    # Cross-validate
    if cross_validate:
        print("\n--- Cross-Validation ---")
        model = EPModel()
        model.cross_validate(X, y, cv=5, verbose=verbose)

    # Train final model
    print("\n--- Training Final Model ---")
    model = EPModel()
    metrics = model.train(X, y, verbose=verbose)

    # Show feature importance
    print("\n--- Feature Importance ---")
    importance = model.get_feature_importance()
    print(importance.to_string(index=False))

    # Save model
    model.save(model_path)

    # Save model metadata to database
    if db_path:
        print("\n--- Saving Model Metadata to Database ---")
        db = EPADatabase(db_path)
        model_id = db.save_model_metadata(
            name=f"EP Model {'-'.join(map(str, seasons))}",
            training_seasons=seasons,
            metrics=metrics,
            model_path=model_path,
        )
        print(f"Model metadata saved with ID: {model_id}")
        db.close()

    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")


def calculate(
    season: int,
    model_path: str = str(DEFAULT_MODEL_PATH),
    output_path: str = None,
    db_path: str = None,
    save_summaries: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Calculate EPA for a season using a trained model.

    Args:
        season: NFL season to calculate EPA for
        model_path: Path to the trained model
        output_path: Path to save results (optional)
        db_path: Path to database for saving results
        save_summaries: Also save player/team summaries to database
        verbose: Print progress information

    Returns:
        DataFrame with EPA calculated for each play
    """
    print(f"\n{'='*60}")
    print(f"Calculating EPA for {season} Season")
    print(f"{'='*60}\n")

    # Load model
    print("--- Loading Model ---")
    model = EPModel(model_path=model_path)

    # Load data
    print("\n--- Loading Play-by-Play Data ---")
    loader = NFLDataLoader()
    df = loader.get_training_data([season])

    # Calculate EPA
    print("\n--- Calculating EPA ---")
    calculator = EPACalculator(model)
    epa_df = calculator.calculate_epa(df)

    # Summary statistics
    print(f"\n--- EPA Summary ---")
    print(f"Total plays analyzed: {len(epa_df):,}")
    print(f"Mean EPA: {epa_df['epa'].mean():.4f}")
    print(f"Std EPA: {epa_df['epa'].std():.4f}")
    print(f"Min EPA: {epa_df['epa'].min():.4f}")
    print(f"Max EPA: {epa_df['epa'].max():.4f}")

    # Save results to file
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if output_path.suffix == ".parquet":
            epa_df.to_parquet(output_path, index=False)
        else:
            epa_df.to_csv(output_path, index=False)

        print(f"\nResults saved to {output_path}")

    # Save results to database
    if db_path:
        print("\n--- Saving to Database ---")
        db = EPADatabase(db_path)

        # Save plays
        db.save_plays(epa_df, season)

        # Save summaries if requested
        if save_summaries:
            # Player summaries for all positions
            for position, col in [("QB", "passer_player_name"), ("RB", "rusher_player_name"), 
                                   ("WR", "receiver_player_name")]:
                try:
                    player_summary = calculator.summarize_by_player(epa_df, player_column=col)
                    db.save_player_stats(player_summary, season, position)
                except Exception as e:
                    print(f"Warning: Could not save {position} stats: {e}")

            # Team summary
            team_summary = calculator.summarize_by_team(epa_df)
            db.save_team_stats(team_summary, season)

        db.close()
        print(f"Data saved to database: {db_path}")

    print(f"\n{'='*60}")
    print("EPA Calculation Complete!")
    print(f"{'='*60}")

    return epa_df


def analyze_players(
    season: int,
    model_path: str = str(DEFAULT_MODEL_PATH),
    position: str = "qb",
    top_n: int = 20,
    min_plays: int = 100,
) -> pd.DataFrame:
    """
    Analyze player performance by EPA.

    Args:
        season: NFL season to analyze
        model_path: Path to the trained model
        position: Position to analyze ('qb', 'rb', 'wr', 'te')
        top_n: Number of top players to show
        min_plays: Minimum plays to qualify

    Returns:
        DataFrame with player EPA statistics
    """
    print(f"\n{'='*60}")
    print(f"Player EPA Analysis - {season} Season")
    print(f"{'='*60}\n")

    # Load model and calculate EPA
    model = EPModel(model_path=model_path)
    loader = NFLDataLoader()
    df = loader.get_training_data([season])

    calculator = EPACalculator(model)
    epa_df = calculator.calculate_epa(df)

    # Select player column based on position
    player_columns = {
        "qb": "passer_player_name",
        "rb": "rusher_player_name",
        "wr": "receiver_player_name",
        "te": "receiver_player_name",
    }
    player_col = player_columns.get(position.lower(), "passer_player_name")

    # Summarize by player
    player_summary = calculator.summarize_by_player(epa_df, player_column=player_col)

    # Filter by minimum plays
    player_summary = player_summary[player_summary["plays"] >= min_plays]

    # Show top players
    print(f"\n--- Top {top_n} Players by Total EPA ({position.upper()}) ---")
    print(f"(Minimum {min_plays} plays)\n")
    top_players = player_summary.head(top_n)
    print(top_players.to_string(index=False))

    return player_summary


def analyze_teams(
    season: int,
    model_path: str = str(DEFAULT_MODEL_PATH),
) -> pd.DataFrame:
    """
    Analyze team performance by EPA.

    Args:
        season: NFL season to analyze
        model_path: Path to the trained model

    Returns:
        DataFrame with team EPA statistics
    """
    print(f"\n{'='*60}")
    print(f"Team EPA Analysis - {season} Season")
    print(f"{'='*60}\n")

    # Load model and calculate EPA
    model = EPModel(model_path=model_path)
    loader = NFLDataLoader()
    df = loader.get_training_data([season])

    calculator = EPACalculator(model)
    epa_df = calculator.calculate_epa(df)

    # Summarize by team
    team_summary = calculator.summarize_by_team(epa_df)

    print("\n--- Team EPA Rankings ---\n")
    print(team_summary.to_string(index=False))

    return team_summary


def query_db(
    db_path: str = DEFAULT_DB_PATH,
    query_type: str = "stats",
    sql: str = None,
    player: str = None,
    team: str = None,
    season: int = None,
    limit: int = 20,
) -> None:
    """
    Query the EPA database.

    Args:
        db_path: Path to the database
        query_type: Type of query (stats, players, teams, plays, sql)
        sql: Custom SQL query (for query_type='sql')
        player: Player name filter
        team: Team filter
        season: Season filter
        limit: Max rows to return
    """
    db = EPADatabase(db_path)

    print(f"\n{'='*60}")
    print("EPA Database Query")
    print(f"{'='*60}\n")

    if query_type == "stats":
        stats = db.get_stats_summary()
        print("Database Statistics:")
        print(f"  Total plays: {stats['total_plays']:,}")
        print(f"  Total players: {stats['total_players']:,}")
        print(f"  Total teams: {stats['total_teams']:,}")
        print(f"  Models: {stats['models']}")
        print(f"  Seasons: {stats['seasons']}")

    elif query_type == "players":
        if player:
            result = db.get_player_epa(player, season=season)
        else:
            sql = "SELECT * FROM player_stats"
            params = []
            if season:
                sql += " WHERE season = ?"
                params.append(season)
            sql += f" ORDER BY total_epa DESC LIMIT {limit}"
            result = db.query(sql, tuple(params))
        
        print(f"Player Stats ({len(result)} results):\n")
        print(result.to_string(index=False))

    elif query_type == "teams":
        result = db.get_team_epa(team=team, season=season)
        print(f"Team Stats ({len(result)} results):\n")
        print(result.to_string(index=False))

    elif query_type == "plays":
        result = db.get_plays(season=season, team=team, player=player, limit=limit)
        print(f"Plays ({len(result)} results):\n")
        # Select key columns for display
        display_cols = ["game_id", "posteam", "down", "ydstogo", "play_type", 
                        "yards_gained", "epa", "passer_player_name"]
        display_cols = [c for c in display_cols if c in result.columns]
        print(result[display_cols].to_string(index=False))

    elif query_type == "sql":
        if not sql:
            print("Error: --sql argument required for sql query type")
            return
        result = db.query(sql)
        print(f"Query Results ({len(result)} rows):\n")
        print(result.to_string(index=False))

    elif query_type == "models":
        result = db.get_models()
        print(f"Saved Models ({len(result)} results):\n")
        print(result.to_string(index=False))

    db.close()


def predict_ep(
    yardline: int,
    down: int,
    ydstogo: int,
    model_path: str = str(DEFAULT_MODEL_PATH),
    time_remaining: int = 900,
    score_diff: int = 0,
) -> float:
    """
    Predict expected points for a specific game situation.

    Args:
        yardline: Distance from opponent's end zone (1-99)
        down: Current down (1-4)
        ydstogo: Yards to first down
        model_path: Path to the trained model
        time_remaining: Seconds remaining in half
        score_diff: Possession team score minus opponent score

    Returns:
        Expected points value
    """
    model = EPModel(model_path=model_path)
    ep = model.predict_ep_for_situation(
        yardline_100=yardline,
        down=down,
        ydstogo=ydstogo,
        half_seconds_remaining=time_remaining,
        score_differential=score_diff,
    )

    print(f"\n{'='*50}")
    print("Expected Points Prediction")
    print(f"{'='*50}")
    print(f"\nSituation:")
    print(f"  Yard line: {yardline} yards from opponent's end zone")
    print(f"  Down: {down}")
    print(f"  Yards to go: {ydstogo}")
    print(f"  Time remaining: {time_remaining} seconds")
    print(f"  Score differential: {score_diff}")
    print(f"\nExpected Points: {ep:.3f}")
    print(f"{'='*50}")

    return ep


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="NFL Expected Points Added (EPA) Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Train a model:
    python main.py train --seasons 2020 2021 2022 2023

  Calculate EPA and save to database:
    python main.py calculate --season 2023 --db epa_data.db

  Query database for player stats:
    python main.py db --type players --player "Mahomes"

  Query database for team stats:
    python main.py db --type teams --season 2023

  Run custom SQL query:
    python main.py db --type sql --sql "SELECT * FROM plays WHERE epa > 3"

  Predict EP for a situation:
    python main.py predict --yardline 25 --down 1 --ydstogo 10
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Test CFB
    cfb_parser = subparsers.add_parser("cfb", help="Test CFB data loader")
    cfb_parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2024],
        help="CFB seasons to use for testing (default: 2024)",
    )

    # Train command
    train_parser = subparsers.add_parser("train", help="Train an Expected Points model")
    train_parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=[2020, 2021, 2022, 2023],
        help="NFL seasons to use for training (default: 2020-2023)",
    )
    train_parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to save the trained model",
    )
    train_parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip cross-validation",
    )
    train_parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Path to database for saving model metadata",
    )

    # Calculate command
    calc_parser = subparsers.add_parser("calculate", help="Calculate EPA for a season")
    calc_parser.add_argument(
        "--season",
        type=int,
        required=True,
        help="NFL season to calculate EPA for",
    )
    calc_parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained model",
    )
    calc_parser.add_argument(
        "--output",
        type=str,
        help="Path to save results (CSV or Parquet)",
    )
    calc_parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Path to database for saving results",
    )
    calc_parser.add_argument(
        "--no-summaries",
        action="store_true",
        help="Skip saving player/team summaries to database",
    )

    # Players command
    players_parser = subparsers.add_parser("players", help="Analyze player EPA")
    players_parser.add_argument(
        "--season",
        type=int,
        required=True,
        help="NFL season to analyze",
    )
    players_parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained model",
    )
    players_parser.add_argument(
        "--position",
        type=str,
        default="qb",
        choices=["qb", "rb", "wr", "te"],
        help="Position to analyze (default: qb)",
    )
    players_parser.add_argument(
        "--top",
        type=int,
        default=20,
        help="Number of top players to show (default: 20)",
    )
    players_parser.add_argument(
        "--min-plays",
        type=int,
        default=100,
        help="Minimum plays to qualify (default: 100)",
    )

    # Teams command
    teams_parser = subparsers.add_parser("teams", help="Analyze team EPA")
    teams_parser.add_argument(
        "--season",
        type=int,
        required=True,
        help="NFL season to analyze",
    )
    teams_parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained model",
    )

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict EP for a situation")
    predict_parser.add_argument(
        "--yardline",
        type=int,
        required=True,
        help="Distance from opponent's end zone (1-99)",
    )
    predict_parser.add_argument(
        "--down",
        type=int,
        required=True,
        help="Current down (1-4)",
    )
    predict_parser.add_argument(
        "--ydstogo",
        type=int,
        required=True,
        help="Yards to first down",
    )
    predict_parser.add_argument(
        "--model-path",
        type=str,
        default=str(DEFAULT_MODEL_PATH),
        help="Path to the trained model",
    )
    predict_parser.add_argument(
        "--time",
        type=int,
        default=900,
        help="Seconds remaining in half (default: 900)",
    )
    predict_parser.add_argument(
        "--score-diff",
        type=int,
        default=0,
        help="Possession team score minus opponent (default: 0)",
    )

    # Database query command
    db_parser = subparsers.add_parser("db", help="Query the EPA database")
    db_parser.add_argument(
        "--path",
        type=str,
        default=DEFAULT_DB_PATH,
        help=f"Path to database file (default: {DEFAULT_DB_PATH})",
    )
    db_parser.add_argument(
        "--type",
        type=str,
        default="stats",
        choices=["stats", "players", "teams", "plays", "models", "sql"],
        help="Query type (default: stats)",
    )
    db_parser.add_argument(
        "--player",
        type=str,
        help="Player name filter (partial match)",
    )
    db_parser.add_argument(
        "--team",
        type=str,
        help="Team abbreviation filter",
    )
    db_parser.add_argument(
        "--season",
        type=int,
        help="Season filter",
    )
    db_parser.add_argument(
        "--sql",
        type=str,
        help="Custom SQL query (for --type sql)",
    )
    db_parser.add_argument(
        "--limit",
        type=int,
        default=20,
        help="Maximum rows to return (default: 20)",
    )

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    if args.command == "train":
        train(
            seasons=args.seasons,
            model_path=args.model_path,
            cross_validate=not args.no_cv,
            db_path=args.db,
        )

    elif args.command == "calculate":
        calculate(
            season=args.season,
            model_path=args.model_path,
            output_path=args.output,
            db_path=args.db,
            save_summaries=not args.no_summaries,
        )

    elif args.command == "players":
        analyze_players(
            season=args.season,
            model_path=args.model_path,
            position=args.position,
            top_n=args.top,
            min_plays=args.min_plays,
        )

    elif args.command == "teams":
        analyze_teams(
            season=args.season,
            model_path=args.model_path,
        )

    elif args.command == "predict":
        predict_ep(
            yardline=args.yardline,
            down=args.down,
            ydstogo=args.ydstogo,
            model_path=args.model_path,
            time_remaining=args.time,
            score_diff=args.score_diff,
        )

    elif args.command == "db":
        query_db(
            db_path=args.path,
            query_type=args.type,
            sql=args.sql,
            player=args.player,
            team=args.team,
            season=args.season,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()

