"""
Machine Learning models for stadium operations
- Attendance forecasting
- Incident prediction
- Resource optimization
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, classification_report, confusion_matrix
)
import xgboost as xgb
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class StadiumMLModels:
    """ML models for stadium operations prediction"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(exist_ok=True)
        
        self.models = {}
        self.results = {}
        
    def prepare_data(self, df, target_col, feature_cols):
        """Prepare train/test split"""
        # Remove NaN
        df = df.dropna(subset=[target_col] + feature_cols)
        
        X = df[feature_cols]
        y = df[target_col]
        
        # Train/test split (chronological for time-series nature)
        split_idx = int(len(df) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")
        
        return X_train, X_test, y_train, y_test
    
    def train_attendance_model(self, df):
        """
        Model 1: Attendance Forecasting
        Predict expected attendance for resource planning
        """
        print("\n" + "=" * 80)
        print("MODEL 1: ATTENDANCE FORECASTING")
        print("=" * 80)
        
        # Features for attendance prediction
        feature_cols = [
            'stadium_capacity', 'stage_numeric', 'match_importance',
            'home_team_strength', 'away_team_strength', 'team_strength_diff',
            'temperature', 'humidity', 'weather_comfort',
            'years_since_first_wc', 'is_modern_era'
        ]
        
        # Remove cols that don't exist
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X_train, X_test, y_train, y_test = self.prepare_data(
            df, 'attendance', feature_cols
        )
        
        # Train multiple models
        models = {
            'random_forest': RandomForestRegressor(
                n_estimators=100, max_depth=10, random_state=42
            ),
            'xgboost': xgb.XGBRegressor(
                n_estimators=100, max_depth=6, learning_rate=0.1,
                random_state=42
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=100, max_depth=5, random_state=42
            )
        }
        
        best_model = None
        best_score = float('inf')
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            model.fit(X_train, y_train)
            
            y_pred = model.predict(X_test)
            
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
            
            print(f"{name} Results:")
            print(f"  MAE: {mae:,.0f}")
            print(f"  RMSE: {rmse:,.0f}")
            print(f"  R²: {r2:.3f}")
            print(f"  MAPE: {mape:.1f}%")
            
            if mae < best_score:
                best_score = mae
                best_model = (name, model)
        
        # Save best model
        self.models['attendance'] = best_model[1]
        joblib.dump(
            best_model[1], 
            self.model_dir / 'attendance_model.joblib'
        )
        
        self.results['attendance'] = {
            'model': best_model[0],
            'mae': best_score,
            'features': feature_cols,
            'test_predictions': best_model[1].predict(X_test),
            'test_actual': y_test
        }
        
        # Feature importance
        if hasattr(best_model[1], 'feature_importances_'):
            importance = pd.DataFrame({
                'feature': feature_cols,
                'importance': best_model[1].feature_importances_
            }).sort_values('importance', ascending=False)
            
            print(f"\nTop 5 features for attendance prediction:")
            print(importance.head())
        
        print(f"\n✅ Best model: {best_model[0]} (MAE: {best_score:,.0f})")
        
    def train_incident_model(self, df):
        """
        Model 2: Incident Prediction
        Predict if match will have high incidents (binary classification)
        """
        print("\n" + "=" * 80)
        print("MODEL 2: INCIDENT PREDICTION")
        print("=" * 80)
        
        # Features for incident prediction
        feature_cols = [
            'attendance_rate', 'stage_numeric', 'match_importance',
            'staff_per_1000_attendees', 'concessions_per_1000_attendees',
            'temperature', 'humidity', 'weather_comfort',
            'team_strength_diff', 'parking_utilization'
        ]
        
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X_train, X_test, y_train, y_test = self.prepare_data(
            df, 'high_incident_event', feature_cols
        )
        
        # Train classification model
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=8,
            class_weight='balanced',
            random_state=42
        )
        
        print("\nTraining Random Forest Classifier...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        try:
            auc = roc_auc_score(y_test, y_pred_proba)
        except:
            auc = 0.0
        
        print(f"\nIncident Prediction Results:")
        print(f"  Accuracy: {accuracy:.3f}")
        print(f"  Precision: {precision:.3f}")
        print(f"  Recall: {recall:.3f}")
        print(f"  F1-Score: {f1:.3f}")
        print(f"  AUC-ROC: {auc:.3f}")
        
        print(f"\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        
        # Save model
        self.models['incidents'] = model
        joblib.dump(model, self.model_dir / 'incident_model.joblib')
        
        self.results['incidents'] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'auc': auc,
            'features': feature_cols
        }
        
        print(f"\n✅ Incident model trained (Accuracy: {accuracy:.3f})")
        
    def train_resource_optimization_model(self, df):
        """
        Model 3: Resource Optimization
        Predict optimal staffing levels
        """
        print("\n" + "=" * 80)
        print("MODEL 3: RESOURCE OPTIMIZATION")
        print("=" * 80)
        
        # Predict total staff needed
        df = df.copy()
        df['total_staff'] = df['security_staff'] + df['medical_staff']
        
        feature_cols = [
            'attendance', 'stage_numeric', 'match_importance',
            'total_incidents_rolling_mean',
            'weather_comfort', 'parking_utilization'
        ]
        
        feature_cols = [col for col in feature_cols if col in df.columns]
        
        X_train, X_test, y_train, y_test = self.prepare_data(
            df, 'total_staff', feature_cols
        )
        
        # Train model
        model = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        
        print("\nTraining XGBoost for resource optimization...")
        model.fit(X_train, y_train)
        
        y_pred = model.predict(X_test)
        
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        print(f"\nResource Optimization Results:")
        print(f"  MAE: {mae:.1f} staff")
        print(f"  RMSE: {rmse:.1f} staff")
        print(f"  R²: {r2:.3f}")
        
        # Save model
        self.models['resources'] = model
        joblib.dump(model, self.model_dir / 'resource_model.joblib')
        
        self.results['resources'] = {
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'features': feature_cols
        }
        
        print(f"\n✅ Resource optimization model trained (MAE: {mae:.1f})")
        
    def train_all_models(self, df):
        """Train all models"""
        print("\n" + "=" * 80)
        print("TRAINING ALL STADIUM OPERATIONS MODELS")
        print("=" * 80)
        
        self.train_attendance_model(df)
        self.train_incident_model(df)
        self.train_resource_optimization_model(df)
        
        print("\n" + "=" * 80)
        print("✅ ALL MODELS TRAINED SUCCESSFULLY")
        print("=" * 80)
        print(f"\nModels saved to: {self.model_dir}")
        
        return self.results
    
    def predict(self, df, model_type='attendance'):
        """Make predictions with trained model"""
        if model_type not in self.models:
            # Try loading from disk
            model_path = self.model_dir / f'{model_type}_model.joblib'
            if model_path.exists():
                self.models[model_type] = joblib.load(model_path)
            else:
                raise ValueError(f"Model {model_type} not trained")
        
        model = self.models[model_type]
        features = self.results[model_type]['features']
        
        X = df[features]
        predictions = model.predict(X)
        
        return predictions


if __name__ == '__main__':
    print("Training stadium operations ML models...")
    
    # Load data
    df = pd.read_csv('data/stadium_operations_features.csv')
    
    # Train models
    ml = StadiumMLModels()
    results = ml.train_all_models(df)
    
    print("\n" + "=" * 80)
    print("MODEL TRAINING SUMMARY")
    print("=" * 80)
    for model_name, metrics in results.items():
        print(f"\n{model_name.upper()}:")
        for metric, value in metrics.items():
            if metric not in ['features', 'test_predictions', 'test_actual']:
                print(f"  {metric}: {value}")
