import os
from dotenv import load_dotenv
import cfbd
from pprint import pprint

load_dotenv()

# Configure with your API key
configuration = cfbd.Configuration(
    access_token = os.environ["CFB_API_KEY"]
)

with cfbd.ApiClient(configuration) as api_client:
    api_instance = cfbd.PlaysApi(api_client)
    
    try:
        # Get plays for a specific game - year and week are REQUIRED
        api_response = api_instance.get_plays(
            year=2024,
            week=1,
            team="Ohio State"  # Optional: filter by team
        )
        
        print(f"Found {len(api_response)} plays\n")
        
        # Print first few plays
        for play in api_response[:30]:
            print(f"{play.down}&{play.distance} at {play.yardline}: {play.play_text}")
            
    except Exception as e:
        print(f"Exception: {e}")