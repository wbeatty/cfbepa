import os
from pathlib import Path
from typing import List, Optional, Dict
from dotenv import load_dotenv
import cfbd
import pandas as pd
from pprint import pprint

load_dotenv()

# Configure with your API key
configuration = cfbd.Configuration(
    access_token = os.environ["CFB_API_KEY"]
)

class CFBDataLoader:
    def __init__(self, cache_dir: Optional[str] = None):
        if cache_dir is None:
            cache_dir = Path(__file__).parent.parent / "data" / "cache"
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_season_cache_path(self, season: int) -> Path:
        return self.cache_dir / f"cfb_pbp_{season}.parquet"

    def load_pbp_data(self, seasons: List[int], use_cache: bool = True, force_refresh: bool = False) -> pd.DataFrame:
        all_dfs = []
    
        for season in seasons:
            cache_path = self._get_season_cache_path(season)
        
            if use_cache and not force_refresh and cache_path.exists():
                print(f"Loading cached data for {season}")
                all_dfs.append(pd.read_parquet(cache_path))
            else:
                print(f"Downloading data for {season}")
                all_plays = self.get_plays(season)
                season_df = self.filter_plays(all_plays)
            
                if use_cache:
                    print(f"Caching {season} to {cache_path}")
                    season_df.to_parquet(cache_path, index=False)
            
                all_dfs.append(season_df)
    
        return pd.concat(all_dfs, ignore_index=True) if all_dfs else pd.DataFrame()

    def get_plays(self, season: int) -> List[cfbd.Play]:
        all_plays = []

        with cfbd.ApiClient(configuration) as api_client:
            games_api = cfbd.GamesApi(api_client)
            plays_api = cfbd.PlaysApi(api_client)

            games = games_api.get_games(year=season, classification="fbs")
            num_games = len(games)
            print(f"Found {num_games} games for season {season}")

            for game in games:
                plays = plays_api.get_plays(year=season, week=game.week, team=game.home_team)
                if plays:
                    num_games -= 1
                    print(f"Found {len(plays)} plays for {game.home_team} vs {game.away_team} in week {game.week} -- {num_games} games remaining")
                    all_plays.extend(plays)
        
        return all_plays

    def filter_plays(self, all_plays: List[cfbd.Play]) -> pd.DataFrame:
        if not all_plays:
            return pd.DataFrame()

        rows = [play.to_dict() for play in all_plays]
        df = pd.DataFrame(rows)

        # Keep only regular plays (run, pass, field goal attempts, punts)
        valid_play_types = ["Rush", "Pass Reception", "Pass Incompletion", "Field Goal Missed", 
                    "Field Goal Good", "Punt", "Sack", "Passing Touchdown", "Rushing Touchdown"]
        df = df[df["playType"].isin(valid_play_types)]

        # Remove plays with missing critical fields
        critical_fields = [
            "yardsToGoal",
            "down",
            "distance",
            "offense",
            "defense",
            "clock",
        ]
        for field in critical_fields:
            df = df[df[field].notna()]

        print(f"Filtered from {len(all_plays):,} to {len(df):,} plays")

        return df

def main():
    loader = CFBDataLoader()
    df = loader.load_pbp_data(seasons=[2023])
    print(df.head())
    print(df.tail())

if __name__ == "__main__":
    main()