"""
Feature engineering for stadium operations prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class StadiumFeatureEngineer:
    """Engineer features for stadium operations models"""
    
    def __init__(self):
        self.scalers = {}
        self.encoders = {}
        
    def create_temporal_features(self, df):
        """Create time-based features"""
        print("Creating temporal features...")
        
        df = df.copy()
        
        # Year-based features
        df['years_since_first_wc'] = df['year'] - df['year'].min()
        df['is_modern_era'] = (df['year'] >= 1990).astype(int)
        df['decade'] = (df['year'] // 10) * 10
        
        return df
    
    def create_match_features(self, df):
        """Create match-specific features"""
        print("Creating match features...")
        
        df = df.copy()
        
        # Stage encoding
        stage_order = {
            'Group': 1,
            'Round of 16': 2, 
            'Quarter-finals': 3,
            'Semi-finals': 4,
            'Final': 5,
            'Third place': 4  # Same importance as semis
        }
        
        df['stage_numeric'] = df['stage'].map(
            lambda x: max([v for k, v in stage_order.items() 
                          if k in str(x)], default=1)
        )
        
        # Team features (historical performance proxy)
        # Using team appearance frequency as proxy for strength
        team_counts = pd.concat([
            df['home_team'].value_counts(),
            df['away_team'].value_counts()
        ]).groupby(level=0).sum()
        
        df['home_team_strength'] = df['home_team'].map(team_counts).fillna(0)
        df['away_team_strength'] = df['away_team'].map(team_counts).fillna(0)
        df['team_strength_diff'] = df['home_team_strength'] - df['away_team_strength']
        
        return df
    
    def create_operational_features(self, df):
        """Create operational and resource features"""
        print("Creating operational features...")
        
        df = df.copy()
        
        # Resource efficiency ratios
        df['staff_per_1000_attendees'] = (
            (df['security_staff'] + df['medical_staff']) / 
            (df['attendance'] / 1000)
        )
        
        df['concessions_per_1000_attendees'] = (
            df['concession_points'] / (df['attendance'] / 1000)
        )
        
        # Revenue per attendee
        df['revenue_per_attendee'] = (
            (df['ticket_revenue'] + df['concession_revenue']) / 
            df['attendance']
        )
        
        # Capacity utilization bins
        df['utilization_category'] = pd.cut(
            df['attendance_rate'],
            bins=[0, 0.6, 0.8, 0.9, 1.0],
            labels=['low', 'medium', 'high', 'full']
        )
        
        # Weather comfort index (simplified)
        df['weather_comfort'] = 1 - (
            abs(df['temperature'] - 22) / 20 +  # Optimal temp ~22°C
            abs(df['humidity'] - 50) / 50        # Optimal humidity ~50%
        ) / 2
        df['weather_comfort'] = df['weather_comfort'].clip(0, 1)
        
        return df
    
    def create_incident_features(self, df):
        """Create incident-related features"""
        print("Creating incident features...")
        
        df = df.copy()
        
        # Total incidents
        df['total_incidents'] = (
            df['security_incidents'] + 
            df['medical_incidents'] + 
            df['technical_incidents']
        )
        
        # Incident rate per 10k attendees
        df['incident_rate_per_10k'] = (
            df['total_incidents'] / (df['attendance'] / 10000)
        )
        
        # High incident flag
        df['high_incident_event'] = (
            df['total_incidents'] > df['total_incidents'].quantile(0.75)
        ).astype(int)
        
        return df
    
    def create_rolling_features(self, df, window=3):
        """Create rolling/lag features"""
        print(f"Creating rolling features (window={window})...")
        
        df = df.copy()
        df = df.sort_values('year')
        
        # Rolling averages
        for col in ['attendance', 'total_incidents', 'attendance_rate']:
            if col in df.columns:
                df[f'{col}_rolling_mean'] = df[col].rolling(
                    window=window, min_periods=1
                ).mean()
                
                df[f'{col}_rolling_std'] = df[col].rolling(
                    window=window, min_periods=1
                ).std().fillna(0)
        
        return df
    
    def encode_categorical(self, df, categorical_cols):
        """Encode categorical variables"""
        print("Encoding categorical variables...")
        
        df = df.copy()
        
        for col in categorical_cols:
            if col in df.columns:
                if col not in self.encoders:
                    self.encoders[col] = LabelEncoder()
                    df[f'{col}_encoded'] = self.encoders[col].fit_transform(
                        df[col].astype(str)
                    )
                else:
                    df[f'{col}_encoded'] = self.encoders[col].transform(
                        df[col].astype(str)
                    )
        
        return df
    
    def scale_features(self, df, numeric_cols):
        """Scale numeric features"""
        print("Scaling numeric features...")
        
        df = df.copy()
        
        for col in numeric_cols:
            if col in df.columns:
                if col not in self.scalers:
                    self.scalers[col] = StandardScaler()
                    df[f'{col}_scaled'] = self.scalers[col].fit_transform(
                        df[[col]]
                    )
                else:
                    df[f'{col}_scaled'] = self.scalers[col].transform(
                        df[[col]]
                    )
        
        return df
    
    def engineer_all_features(self, df, fit=True):
        """Apply all feature engineering"""
        print("\n" + "=" * 80)
        print("FEATURE ENGINEERING PIPELINE")
        print("=" * 80 + "\n")
        
        df = df.copy()
        
        # Create features
        df = self.create_temporal_features(df)
        df = self.create_match_features(df)
        df = self.create_operational_features(df)
        df = self.create_incident_features(df)
        df = self.create_rolling_features(df)
        
        # Encode categoricals
        categorical_cols = ['stage', 'utilization_category']
        df = self.encode_categorical(df, categorical_cols)
        
        # Scale numeric features (optional - keep original for interpretability)
        numeric_cols_to_scale = [
            'temperature', 'humidity', 'match_importance',
            'staff_per_1000_attendees', 'weather_comfort'
        ]
        # df = self.scale_features(df, numeric_cols_to_scale)
        
        print("\n" + "=" * 80)
        print(f"✅ Feature engineering complete: {df.shape[1]} total features")
        print("=" * 80 + "\n")
        
        return df


if __name__ == '__main__':
    # Test feature engineering
    print("Testing feature engineering...")
    
    # Load data
    df = pd.read_csv('data/stadium_operations.csv')
    
    # Engineer features
    engineer = StadiumFeatureEngineer()
    df_features = engineer.engineer_all_features(df)
    
    # Save
    df_features.to_csv('data/stadium_operations_features.csv', index=False)
    
    print(f"\nSample features:")
    print(df_features[['attendance', 'total_incidents', 'weather_comfort', 
                       'incident_rate_per_10k']].head())
    
    print(f"\n✅ Features saved to data/stadium_operations_features.csv")
