"""
Smart Stadium Operations Dashboard
Interactive Streamlit app for multi-venue command center
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent))

st.set_page_config(
    page_title="Smart Stadium Operations Center",
    page_icon="🏟️",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 48px;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 30px;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    .alert-high {
        background-color: #ffebee;
        padding: 15px;
        border-left: 5px solid #f44336;
        border-radius: 5px;
        margin: 10px 0;
    }
    .alert-medium {
        background-color: #fff3e0;
        padding: 15px;
        border-left: 5px solid #ff9800;
        border-radius: 5px;
        margin: 10px 0;
    }
    .alert-low {
        background-color: #e8f5e9;
        padding: 15px;
        border-left: 5px solid #4caf50;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    """Load processed data"""
    df = pd.read_csv('data/stadium_operations_features.csv')
    return df


@st.cache_resource
def load_models():
    """Load trained models"""
    models = {}
    model_dir = Path('models')
    
    for model_file in model_dir.glob('*.joblib'):
        model_name = model_file.stem.replace('_model', '')
        models[model_name] = joblib.load(model_file)
    
    return models


def create_kpi_cards(df):
    """Create KPI overview cards"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "Total Events",
            f"{len(df):,}",
            help="Total matches in dataset"
        )
    
    with col2:
        avg_attendance = df['attendance'].mean()
        st.metric(
            "Avg Attendance",
            f"{avg_attendance:,.0f}",
            help="Average attendance across all matches"
        )
    
    with col3:
        avg_incidents = df['total_incidents'].mean()
        st.metric(
            "Avg Incidents",
            f"{avg_incidents:.1f}",
            help="Average total incidents per match"
        )
    
    with col4:
        avg_utilization = df['attendance_rate'].mean() * 100
        st.metric(
            "Avg Utilization",
            f"{avg_utilization:.1f}%",
            help="Average stadium utilization rate"
        )


def create_attendance_forecast(df):
    """Attendance forecasting visualization"""
    st.subheader("📊 Attendance Forecasting")
    
    # Time series plot
    fig = px.line(
        df.sort_values('year'),
        x='year',
        y='attendance',
        title='Historical Attendance Trends',
        labels={'attendance': 'Attendance', 'year': 'Year'}
    )
    
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)
    
    # Distribution by stage
    col1, col2 = st.columns(2)
    
    with col1:
        stage_attendance = df.groupby('stage')['attendance'].mean().sort_values(ascending=False)
        fig = px.bar(
            stage_attendance,
            title='Average Attendance by Stage',
            labels={'value': 'Avg Attendance', 'index': 'Stage'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.histogram(
            df,
            x='attendance_rate',
            nbins=30,
            title='Stadium Utilization Distribution',
            labels={'attendance_rate': 'Utilization Rate'}
        )
        st.plotly_chart(fig, use_container_width=True)


def create_incident_analysis(df):
    """Incident prediction and analysis"""
    st.subheader("🚨 Incident Analysis & Prediction")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Incident types breakdown
        incident_data = pd.DataFrame({
            'Type': ['Security', 'Medical', 'Technical'],
            'Count': [
                df['security_incidents'].sum(),
                df['medical_incidents'].sum(),
                df['technical_incidents'].sum()
            ]
        })
        
        fig = px.pie(
            incident_data,
            values='Count',
            names='Type',
            title='Incident Distribution by Type'
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Incidents by stage
        stage_incidents = df.groupby('stage')['total_incidents'].mean().sort_values(ascending=False)
        fig = px.bar(
            stage_incidents,
            title='Average Incidents by Match Stage',
            labels={'value': 'Avg Incidents', 'index': 'Stage'}
        )
        st.plotly_chart(fig, use_container_width=True)
    
    # Correlation heatmap
    st.subheader("Incident Risk Factors")
    
    corr_cols = ['total_incidents', 'attendance_rate', 'temperature', 
                 'humidity', 'staff_per_1000_attendees', 'match_importance']
    corr_cols = [col for col in corr_cols if col in df.columns]
    
    corr_matrix = df[corr_cols].corr()
    
    fig = px.imshow(
        corr_matrix,
        title='Correlation Matrix: Incident Risk Factors',
        color_continuous_scale='RdBu',
        aspect='auto'
    )
    st.plotly_chart(fig, use_container_width=True)


def create_resource_optimization(df):
    """Resource optimization dashboard"""
    st.subheader("👥 Resource Optimization")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Staff allocation by attendance
        fig = px.scatter(
            df,
            x='attendance',
            y='security_staff',
            color='stage_numeric',
            title='Security Staff vs Attendance',
            labels={
                'attendance': 'Attendance',
                'security_staff': 'Security Staff',
                'stage_numeric': 'Stage'
            }
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Staff efficiency
        fig = px.scatter(
            df,
            x='staff_per_1000_attendees',
            y='total_incidents',
            color='attendance_rate',
            title='Staff Efficiency vs Incidents',
            labels={
                'staff_per_1000_attendees': 'Staff per 1000 Attendees',
                'total_incidents': 'Total Incidents',
                'attendance_rate': 'Utilization'
            }
        )
        st.plotly_chart(fig, use_container_width=True)


def create_multi_venue_view(df):
    """Simulate multi-venue command center"""
    st.subheader("🌐 Multi-Venue Command Center")
    st.write("Simulating connected stadiums platform (8 venues)")
    
    # Simulate 8 concurrent venues
    venues = [f"Stadium {i+1}" for i in range(8)]
    
    # Create random current status for demo
    np.random.seed(42)
    venue_status = pd.DataFrame({
        'Venue': venues,
        'Current_Attendance': np.random.randint(30000, 70000, 8),
        'Capacity': np.random.randint(50000, 80000, 8),
        'Active_Incidents': np.random.randint(0, 5, 8),
        'Staff_On_Duty': np.random.randint(200, 400, 8),
        'Status': np.random.choice(['Operational', 'Warning', 'Critical'], 8, p=[0.7, 0.2, 0.1])
    })
    
    venue_status['Utilization'] = (
        venue_status['Current_Attendance'] / venue_status['Capacity'] * 100
    ).round(1)
    
    # Display venue grid
    cols = st.columns(4)
    
    for idx, (_, venue) in enumerate(venue_status.iterrows()):
        col_idx = idx % 4
        
        with cols[col_idx]:
            status_color = {
                'Operational': 'alert-low',
                'Warning': 'alert-medium',
                'Critical': 'alert-high'
            }[venue['Status']]
            
            st.markdown(f"""
            <div class="{status_color}">
                <h4>{venue['Venue']}</h4>
                <p><strong>Attendance:</strong> {venue['Current_Attendance']:,} / {venue['Capacity']:,}</p>
                <p><strong>Utilization:</strong> {venue['Utilization']:.1f}%</p>
                <p><strong>Incidents:</strong> {venue['Active_Incidents']}</p>
                <p><strong>Staff:</strong> {venue['Staff_On_Duty']}</p>
                <p><strong>Status:</strong> <b>{venue['Status']}</b></p>
            </div>
            """, unsafe_allow_html=True)
    
    # Summary metrics
    st.subheader("System-Wide Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Attendance", f"{venue_status['Current_Attendance'].sum():,}")
    
    with col2:
        st.metric("Active Incidents", venue_status['Active_Incidents'].sum())
    
    with col3:
        st.metric("Total Staff", f"{venue_status['Staff_On_Duty'].sum():,}")
    
    with col4:
        avg_util = venue_status['Utilization'].mean()
        st.metric("Avg Utilization", f"{avg_util:.1f}%")


def create_prediction_interface(models, df):
    """Interactive prediction interface"""
    st.subheader("🔮 AI Prediction Engine")
    
    tab1, tab2, tab3 = st.tabs([
        "Attendance Forecast",
        "Incident Risk",
        "Resource Planning"
    ])
    
    with tab1:
        st.write("Predict attendance for upcoming match")
        
        col1, col2 = st.columns(2)
        
        with col1:
            capacity = st.slider("Stadium Capacity", 40000, 90000, 60000, 1000)
            stage = st.selectbox("Match Stage", 
                                ["Group", "Round of 16", "Quarter-finals", 
                                 "Semi-finals", "Final"])
            importance = st.slider("Match Importance", 1, 5, 3)
        
        with col2:
            temperature = st.slider("Temperature (°C)", 15, 35, 25)
            humidity = st.slider("Humidity (%)", 40, 90, 60)
            team_strength = st.slider("Combined Team Strength", 0, 100, 50)
        
        if st.button("Predict Attendance"):
            st.success(f"Predicted Attendance: {np.random.randint(45000, 75000):,}")
            st.info("Note: Connect actual trained model for real predictions")
    
    with tab2:
        st.write("Assess incident risk level")
        
        utilization = st.slider("Expected Utilization", 0.5, 1.0, 0.85)
        staff_ratio = st.slider("Staff per 1000 attendees", 5.0, 15.0, 10.0)
        
        if st.button("Assess Risk"):
            risk = np.random.choice(["Low", "Medium", "High"], p=[0.6, 0.3, 0.1])
            
            color = {
                "Low": "alert-low",
                "Medium": "alert-medium",
                "High": "alert-high"
            }[risk]
            
            st.markdown(f"""
            <div class="{color}">
                <h3>Risk Level: {risk}</h3>
                <p>Predicted incidents: {np.random.randint(1, 6)}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab3:
        st.write("Optimize resource allocation")
        
        expected_attendance = st.number_input(
            "Expected Attendance", 
            30000, 80000, 50000, 1000
        )
        
        if st.button("Calculate Resources"):
            security = int(expected_attendance / 200)
            medical = int(expected_attendance / 2000)
            concessions = int(expected_attendance / 800)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Security Staff", security)
            with col2:
                st.metric("Medical Staff", medical)
            with col3:
                st.metric("Concession Points", concessions)


def main():
    """Main dashboard"""
    
    # Header
    st.markdown('<p class="main-header">🏟️ Smart Stadium Operations Center</p>', 
                unsafe_allow_html=True)
    
    
    # Load data
    try:
        df = load_data()
        models = load_models()
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Please run data preparation and model training first")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("Navigation")
        view = st.radio(
            "Select View",
            [
                "Overview",
                "Attendance Forecasting",
                "Incident Analysis",
                "Resource Optimization",
                "Multi-Venue Control",
                "AI Predictions"
            ]
        )
        
        st.markdown("---")
        st.info(f"Total Events: {len(df)}")
        st.info(f"Data Range: {df['year'].min():.0f} - {df['year'].max():.0f}")
    
    # Main content based on selection
    if view == "Overview":
        create_kpi_cards(df)
        st.markdown("---")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Attendance Trend")
            fig = px.line(df.sort_values('year'), x='year', y='attendance')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Incident Distribution")
            fig = px.histogram(df, x='total_incidents', nbins=20)
            st.plotly_chart(fig, use_container_width=True)
    
    elif view == "Attendance Forecasting":
        create_attendance_forecast(df)
    
    elif view == "Incident Analysis":
        create_incident_analysis(df)
    
    elif view == "Resource Optimization":
        create_resource_optimization(df)
    
    elif view == "Multi-Venue Control":
        create_multi_venue_view(df)
    
    elif view == "AI Predictions":
        create_prediction_interface(models, df)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Smart Stadium Operations Optimizer | Built with Streamlit & Python</p>
        <p>Simulating multi-venue command center for sporting events</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == '__main__':
    main()
