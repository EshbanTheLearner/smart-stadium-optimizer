"""
Main runner script for Smart Stadium Operations Optimizer
Orchestrates the entire pipeline: data loading → feature engineering → model training → dashboard
"""

import sys
from pathlib import Path
import subprocess

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))

from data_loader import WorldCupDataLoader
from feature_engineering import StadiumFeatureEngineer
from models import StadiumMLModels


def print_banner(text):
    """Print fancy banner"""
    print("\n" + "=" * 80)
    print(text.center(80))
    print("=" * 80 + "\n")


def run_pipeline():
    """Run complete ML pipeline"""
    
    print_banner("🏟️ SMART STADIUM OPERATIONS OPTIMIZER")
    print("Automated ML Pipeline for Stadium Management\n")
    
    # Step 1: Load Data
    print_banner("STEP 1: DATA LOADING")
    
    loader = WorldCupDataLoader()
    
    try:
        data = loader.load_all_data()
        synthetic_df = data['synthetic']
        
        # Save synthetic data
        synthetic_df.to_csv('data/stadium_operations.csv', index=False)
        print(f"✅ Data loaded: {len(synthetic_df)} matches")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease download FIFA World Cup data first:")
        loader.download_instructions()
        return False
    
    # Step 2: Feature Engineering
    print_banner("STEP 2: FEATURE ENGINEERING")
    
    engineer = StadiumFeatureEngineer()
    df_features = engineer.engineer_all_features(synthetic_df)
    
    # Save features
    df_features.to_csv('data/stadium_operations_features.csv', index=False)
    print(f"✅ Features engineered: {df_features.shape[1]} total features")
    
    # Step 3: Model Training
    print_banner("STEP 3: MODEL TRAINING")
    
    ml = StadiumMLModels()
    results = ml.train_all_models(df_features)
    
    print("\n✅ All models trained successfully!")
    
    # Step 4: Model Summary
    print_banner("MODEL PERFORMANCE SUMMARY")
    
    print("\n📊 ATTENDANCE FORECASTING")
    print(f"  Model: {results['attendance']['model']}")
    print(f"  MAE: {results['attendance']['mae']:,.0f} attendees")
    
    print("\n🚨 INCIDENT PREDICTION")
    print(f"  Accuracy: {results['incidents']['accuracy']:.3f}")
    print(f"  F1-Score: {results['incidents']['f1']:.3f}")
    print(f"  AUC-ROC: {results['incidents']['auc']:.3f}")
    
    print("\n👥 RESOURCE OPTIMIZATION")
    print(f"  MAE: {results['resources']['mae']:.1f} staff")
    print(f"  R²: {results['resources']['r2']:.3f}")
    
    # Step 5: Next Steps
    print_banner("✅ PIPELINE COMPLETE!")
    
    print("\n🚀 Next Steps:")
    print("\n1. Launch Dashboard:")
    print("   streamlit run dashboard.py")
    print("\n2. Start API Server:")
    print("   python deployment/api.py")
    print("\n3. View Results:")
    print("   - Models saved in: models/")
    print("   - Data saved in: data/")
    
    return True


def launch_dashboard():
    """Launch Streamlit dashboard"""
    print_banner("🚀 LAUNCHING DASHBOARD")
    print("Opening Streamlit dashboard at http://localhost:8501\n")
    
    subprocess.run(['streamlit', 'run', 'dashboard.py'])


def main():
    """Main entry point"""
    
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Smart Stadium Operations Optimizer'
    )
    
    parser.add_argument(
        '--mode',
        choices=['pipeline', 'dashboard', 'both'],
        default='both',
        help='Run mode: pipeline only, dashboard only, or both'
    )
    
    args = parser.parse_args()
    
    if args.mode in ['pipeline', 'both']:
        success = run_pipeline()
        
        if not success:
            print("\n❌ Pipeline failed. Please fix errors and try again.")
            return
    
    if args.mode in ['dashboard', 'both']:
        print("\n")
        user_input = input("Launch dashboard now? (y/n): ")
        
        if user_input.lower() == 'y':
            launch_dashboard()
        else:
            print("\nTo launch dashboard later, run:")
            print("  streamlit run dashboard.py")


if __name__ == '__main__':
    main()
