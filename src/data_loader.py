"""
Data loader for FIFA World Cup historical data
Downloads and processes data from Kaggle
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

class WorldCupDataLoader:
    """Load and preprocess FIFA World Cup data"""
    
    def __init__(self, data_dir='data'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)
        
    def download_instructions(self):
        """Print instructions for downloading data"""
        print("=" * 80)
        print("DATA DOWNLOAD INSTRUCTIONS")
        print("=" * 80)
        print("\n1. Go to: https://www.kaggle.com/datasets/abecklas/fifa-world-cup")
        print("2. Download the dataset (requires Kaggle account)")
        print("3. Extract all CSV files to the 'data/' folder")
        print("\nRequired files:")
        print("  - WorldCupMatches.csv")
        print("  - WorldCups.csv")
        print("  - WorldCupPlayers.csv (optional)")
        print("\n4. Run this script again\n")
        print("=" * 80)
        
    def load_matches(self):
        """Load match data"""
        filepath = self.data_dir / 'WorldCupMatches.csv'
        
        if not filepath.exists():
            self.download_instructions()
            raise FileNotFoundError(f"File not found: {filepath}")
            
        print(f"Loading match data from {filepath}")
        df = pd.read_csv(filepath, encoding='latin-1')
        
        print(f"Loaded {len(df)} matches")
        return df
    
    def load_tournaments(self):
        """Load tournament data"""
        filepath = self.data_dir / 'WorldCups.csv'
        
        if not filepath.exists():
            self.download_instructions()
            raise FileNotFoundError(f"File not found: {filepath}")
            
        print(f"Loading tournament data from {filepath}")
        df = pd.read_csv(filepath, encoding='latin-1')
        
        print(f"Loaded {len(df)} tournaments")
        return df
    
    def create_synthetic_data(self, matches_df):
        """
        Create synthetic operational data for stadium management
        This simulates IoT sensors, attendance, incidents, etc.
        """
        print("\nGenerating synthetic operational data...")
        
        np.random.seed(42)
        n_matches = len(matches_df)
        
        # Attendance data (based on stadium capacity)
        synthetic_data = pd.DataFrame({
            'match_id': range(n_matches),
            'year': matches_df['Year'],
            'stage': matches_df['Stage'],
            'home_team': matches_df['Home Team Name'],
            'away_team': matches_df['Away Team Name'],
            'attendance': matches_df['Attendance'],
            
            # Stadium operations
            'stadium_capacity': np.random.randint(40000, 90000, n_matches),
            'security_staff': np.random.randint(200, 500, n_matches),
            'medical_staff': np.random.randint(20, 50, n_matches),
            'concession_points': np.random.randint(30, 80, n_matches),
            
            # Incidents (simulated)
            'security_incidents': np.random.poisson(2, n_matches),
            'medical_incidents': np.random.poisson(3, n_matches),
            'technical_incidents': np.random.poisson(1, n_matches),
            
            # Revenue (simulated)
            'ticket_revenue': np.random.uniform(2e6, 8e6, n_matches),
            'concession_revenue': np.random.uniform(500000, 2000000, n_matches),
            
            # Weather (simulated)
            'temperature': np.random.uniform(15, 35, n_matches),
            'humidity': np.random.uniform(40, 90, n_matches),
            
            # Operational metrics
            'avg_wait_time_entry': np.random.uniform(5, 30, n_matches),
            'avg_wait_time_food': np.random.uniform(3, 20, n_matches),
            'parking_utilization': np.random.uniform(0.6, 0.95, n_matches),
        })
        
        # Clean attendance data
        synthetic_data['attendance'] = pd.to_numeric(
            synthetic_data['attendance'].astype(str).str.replace('.', ''), 
            errors='coerce'
        )
        synthetic_data['attendance'] = synthetic_data['attendance'].fillna(
            synthetic_data['stadium_capacity'] * 0.85
        )
        
        # Calculate utilization
        synthetic_data['attendance_rate'] = (
            synthetic_data['attendance'] / synthetic_data['stadium_capacity']
        ).clip(0, 1)
        
        # Add match importance factor
        importance_map = {
            'Final': 5,
            'Semi-finals': 4,
            'Quarter-finals': 3,
            'Round of 16': 2,
            'Group': 1
        }
        
        synthetic_data['match_importance'] = synthetic_data['stage'].map(
            lambda x: max([v for k, v in importance_map.items() if k in str(x)], default=1)
        )
        
        print(f"Generated synthetic data for {n_matches} matches")
        return synthetic_data
    
    def load_all_data(self):
        """Load and combine all data"""
        matches = self.load_matches()
        tournaments = self.load_tournaments()
        synthetic = self.create_synthetic_data(matches)
        
        return {
            'matches': matches,
            'tournaments': tournaments,
            'synthetic': synthetic
        }


if __name__ == '__main__':
    loader = WorldCupDataLoader()
    
    try:
        data = loader.load_all_data()
        
        print("\n" + "=" * 80)
        print("DATA LOADED SUCCESSFULLY")
        print("=" * 80)
        print(f"\nMatches: {len(data['matches'])} rows")
        print(f"Tournaments: {len(data['tournaments'])} rows")
        print(f"Synthetic operational data: {len(data['synthetic'])} rows")
        
        # Save processed data
        data['synthetic'].to_csv('data/stadium_operations.csv', index=False)
        print(f"\nSaved stadium operations data to data/stadium_operations.csv")
        
        print("\n✅ Ready for model training!")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease download the data first (see instructions above)")
