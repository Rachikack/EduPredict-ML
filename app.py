"""
EduPredict AI – Streamlit web application.
"""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictor import load_metadata, load_model, predict_performance
from src.preprocessing import DATA_PATH, MODEL_PATH, load_dataset, load_scaler
from src.recommender import generate_recommendations, identify_risk_factors


# -------------------------------------------------------------------
# PAGE CONFIGURATION
# -------------------------------------------------------------------

st.set_page_config(
    page_title="EduPredict AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------------------------------------------------------
# CUSTOM STYLING
# -------------------------------------------------------------------

st.markdown(
    """
    <style>
    .main-header {
        font-size: 2.4rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 1.5rem;
    }

    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 12px;
        color: white;
        text-align: center;
    }

    .recommendation-box {
        background-color: #f0f2f6;
        border-left: 4px solid #667eea;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
        border-radius: 0 8px 8px 0;
        color: #1a1a2e !important;
    }

    .recommendation-box strong {
        color: #1a1a2e !important;
    }

    .risk-factor {
        background-color: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        border-radius: 0 6px 6px 0;
        color: #664d03 !important;
        font-weight: 500;
    }

    .risk-factor strong {
        color: #664d03 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# HEADER
# -------------------------------------------------------------------

def render_header() -> None:
    """Display application header and description."""

    st.markdown(
        '<div class="main-header">🎓 EduPredict AI</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="sub-header">'
        "AI-Powered Student Performance Predictor"
        "</div>",
        unsafe_allow_html=True,
    )

    st.write(
        "Enter a student's academic and behavioral information to predict "
        "their expected final score, assess academic risk, and receive "
        "personalized recommendations."
    )


# -------------------------------------------------------------------
# MODEL AVAILABILITY
# -------------------------------------------------------------------

def check_model_availability() -> tuple[bool, str]:
    """Check if trained model artifacts exist."""

    if not MODEL_PATH.exists():
        return False, (
            "⚠️ **Model not found.** Please train the model first:\n\n"
            "```bash\n"
            "python generate_dataset.py\n"
            "python train_model.py\n"
            "```"
        )

    try:
        load_model()
        load_scaler()
        load_metadata()
        return True, ""

    except Exception as exc:
        return False, f"⚠️ **Error loading model:** {exc}"


@st.cache_resource
def get_model_artifacts():
    """Load and cache model artifacts."""

    return {
        "model": load_model(),
        "scaler": load_scaler(),
        "metadata": load_metadata(),
    }


@st.cache_data
def get_dataset_stats():
    """Load dataset for explorer section."""

    return load_dataset()


# -------------------------------------------------------------------
# STUDENT INPUT
# -------------------------------------------------------------------

def collect_student_input() -> dict:
    """Collect student input from sidebar form."""

    st.sidebar.header("📋 Student Information")

    attendance = st.sidebar.slider(
        "Attendance Percentage (%)",
        min_value=0,
        max_value=100,
        value=85,
        step=1,
    )

    study_hours = st.sidebar.number_input(
        "Study Hours Per Day",
        min_value=0.0,
        max_value=16.0,
        value=3.0,
        step=0.5,
    )

    previous_score = st.sidebar.slider(
        "Previous Score",
        min_value=0,
        max_value=100,
        value=72,
        step=1,
    )

    assignment_score = st.sidebar.slider(
        "Assignment Score",
        min_value=0,
        max_value=100,
        value=75,
        step=1,
    )

    midterm_score = st.sidebar.slider(
        "Midterm Score",
        min_value=0,
        max_value=100,
        value=70,
        step=1,
    )

    sleep_hours = st.sidebar.number_input(
        "Sleep Hours",
        min_value=0.0,
        max_value=14.0,
        value=7.0,
        step=0.5,
    )

    participation = st.sidebar.slider(
        "Class Participation (1–10)",
        min_value=1,
        max_value=10,
        value=6,
        step=1,
    )

    extracurricular = st.sidebar.number_input(
        "Extracurricular Hours Per Week",
        min_value=0.0,
        max_value=20.0,
        value=3.0,
        step=0.5,
    )

    internet_access = st.sidebar.radio(
        "Internet Access",
        options=["Yes", "No"],
        index=0,
    )

    completion_rate = st.sidebar.slider(
        "Assignment Completion Rate (%)",
        min_value=0,
        max_value=100,
        value=80,
        step=1,
    )

    return {
        "attendance_percentage": attendance,
        "study_hours_per_day": study_hours,
        "previous_score": previous_score,
        "assignment_score": assignment_score,
        "midterm_score": midterm_score,
        "sleep_hours": sleep_hours,
        "class_participation": participation,
        "extracurricular_hours": extracurricular,
        "internet_access": internet_access,
        "assignment_completion_rate": completion_rate,
    }


# -------------------------------------------------------------------
# CHARTS
# -------------------------------------------------------------------

def create_factor_chart(student_data: dict) -> go.Figure:
    """Create a bar chart of key student input factors."""

    labels = [
        "Attendance",
        "Study Hrs",
        "Previous",
        "Assignment",
        "Midterm",
        "Sleep",
        "Participation",
    ]

    values = [
        student_data["attendance_percentage"],
        student_data["study_hours_per_day"] * 10,
        student_data["previous_score"],
        student_data["assignment_score"],
        student_data["midterm_score"],
        student_data["sleep_hours"] * 10,
        student_data["class_participation"] * 10,
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=values,
                marker_color=[
                    "#667eea",
                    "#764ba2",
                    "#f093fb",
                    "#4facfe",
                    "#43e97b",
                    "#fa709a",
                    "#fee140",
                ],
                text=[f"{v:.0f}" for v in values],
                textposition="outside",
            )
        ]
    )

    fig.update_layout(
        title="Student Input Factors Overview",
        yaxis_title="Score / Scaled Value",
        height=380,
        margin=dict(t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


def create_comparison_chart(predicted: float, previous: float) -> go.Figure:
    """Create predicted vs previous score comparison chart."""

    fig = go.Figure(
        data=[
            go.Bar(
                x=["Previous Score", "Predicted Final Score"],
                y=[previous, predicted],
                marker_color=["#94a3b8", "#667eea"],
                text=[f"{previous:.1f}", f"{predicted:.1f}"],
                textposition="outside",
            )
        ]
    )

    fig.update_layout(
        title="Predicted Score vs Previous Score",
        yaxis=dict(range=[0, 105]),
        height=350,
        margin=dict(t=50, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )

    return fig


# -------------------------------------------------------------------
# RISK FACTORS
# -------------------------------------------------------------------

def render_risk_factors(student_data: dict) -> None:
    """Render risk factor warnings with readable contrast."""

    risk_factors = identify_risk_factors(student_data)

    if not risk_factors:
        return

    st.subheader("⚠️ Factors That May Affect Performance")

    for factor in risk_factors:
        st.markdown(
            f"""
            <div class="risk-factor">
                {factor}
            </div>
            """,
            unsafe_allow_html=True,
        )


# -------------------------------------------------------------------
# RECOMMENDATIONS
# -------------------------------------------------------------------

def render_recommendations(recommendations: list) -> None:
    """Render personalized recommendations as visible cards."""

    st.subheader("💡 Personalized Recommendations")

    if not recommendations:
        st.info("No specific recommendations at this time.")
        return

    for rec in recommendations:
        icon = rec.get("icon", "💡")
        title = rec.get("title", "Recommendation")
        message = rec.get("message", "")

        st.markdown(
            f"""
            <div class="recommendation-box">
                <strong>{icon} {title}</strong>
                <br><br>
                {message}
            </div>
            """,
            unsafe_allow_html=True,
        )


# -------------------------------------------------------------------
# RESULTS
# -------------------------------------------------------------------

def render_results(
    student_data: dict,
    prediction: dict,
    recommendations: list,
) -> None:
    """Render prediction dashboard and visualizations."""

    st.markdown("---")
    st.subheader("📊 Prediction Results")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Predicted Final Score",
            value=f"{prediction['predicted_score']:.1f} / 100",
        )

    with col2:
        st.markdown(
            f"### {prediction['performance_emoji']} "
            f"{prediction['performance_level'].upper()}"
        )
        st.caption("Performance Level")

    with col3:
        st.markdown(
            f"### {prediction['risk_emoji']} "
            f"{prediction['risk_level'].upper()}"
        )
        st.caption("Academic Risk Level")

    st.markdown("---")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.plotly_chart(
            create_factor_chart(student_data),
            width="stretch",
        )

    with chart_col2:
        st.plotly_chart(
            create_comparison_chart(
                prediction["predicted_score"],
                student_data["previous_score"],
            ),
            width="stretch",
        )

    # Risk factors
    render_risk_factors(student_data)

    # Personalized recommendations
    render_recommendations(recommendations)


# -------------------------------------------------------------------
# MODEL INFORMATION
# -------------------------------------------------------------------

def render_model_info(metadata: dict) -> None:
    """Render expandable model information section."""

    with st.expander("🤖 About the AI Model"):

        metrics = metadata.get("metrics", {})

        st.markdown(
            f"""
            | Detail | Value |
            |--------|-------|
            | **Model Used** | {metadata.get("model_name", "N/A")} |
            | **MAE** | {metrics.get("mae", "N/A")} |
            | **RMSE** | {metrics.get("rmse", "N/A")} |
            | **R²** | {metrics.get("r2", "N/A")} |
            | **Training Samples** | {metadata.get("n_training_samples", "N/A")} |
            | **Features** | {metadata.get("n_features", "N/A")} |
            """
        )

        st.info(
            "This prediction is an **estimation** based on the provided "
            "academic and behavioral data. It should not be treated as a "
            "definitive assessment of a student's future academic outcome."
        )


# -------------------------------------------------------------------
# DATASET EXPLORER
# -------------------------------------------------------------------

def render_dataset_explorer() -> None:
    """Render optional dataset explorer section."""

    with st.expander("📊 Dataset Explorer"):

        try:
            df = get_dataset_stats()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Students", len(df))
            col2.metric(
                "Avg Final Score",
                f"{df['final_score'].mean():.1f}",
            )
            col3.metric(
                "Avg Attendance",
                f"{df['attendance_percentage'].mean():.1f}%",
            )
            col4.metric(
                "Avg Study Hours",
                f"{df['study_hours_per_day'].mean():.1f}",
            )

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:
                fig = go.Figure(
                    data=[
                        go.Histogram(
                            x=df["final_score"],
                            nbinsx=25,
                        )
                    ]
                )

                fig.update_layout(
                    title="Final Score Distribution",
                    xaxis_title="Final Score",
                    height=300,
                    margin=dict(t=40, b=40),
                )

                st.plotly_chart(fig, width="stretch")

            with chart_col2:
                fig = go.Figure(
                    data=[
                        go.Scatter(
                            x=df["study_hours_per_day"],
                            y=df["final_score"],
                            mode="markers",
                            marker=dict(
                                color=df["attendance_percentage"],
                                colorscale="Viridis",
                            ),
                            opacity=0.6,
                        )
                    ]
                )

                fig.update_layout(
                    title="Study Hours vs Final Score",
                    xaxis_title="Study Hours/Day",
                    yaxis_title="Final Score",
                    height=300,
                    margin=dict(t=40, b=40),
                )

                st.plotly_chart(fig, width="stretch")

        except FileNotFoundError:
            st.warning(
                f"Dataset not found at `{DATA_PATH}`. "
                "Run `python generate_dataset.py` first."
            )

        except Exception as exc:
            st.error(f"Could not load dataset: {exc}")


# -------------------------------------------------------------------
# MAIN
# -------------------------------------------------------------------

def main() -> None:
    """Main application entry point."""

    render_header()

    model_ready, error_message = check_model_availability()

    if not model_ready:
        st.error(error_message)
        render_dataset_explorer()
        return

    artifacts = get_model_artifacts()

    student_data = collect_student_input()

    st.sidebar.markdown("---")

    predict_clicked = st.sidebar.button(
        "🔮 Predict Performance",
        type="primary",
        use_container_width=True,
    )

    if predict_clicked:

        try:
            prediction = predict_performance(
                student_data,
                model=artifacts["model"],
                scaler=artifacts["scaler"],
            )

            recommendations = generate_recommendations(
                student_data,
                prediction,
            )

            render_results(
                student_data,
                prediction,
                recommendations,
            )

        except ValueError as exc:
            st.error(f"Invalid input: {exc}")

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")

    else:
        st.info(
            "👈 Enter student details in the sidebar and click "
            "**Predict Performance** to see results."
        )

    render_model_info(artifacts["metadata"])
    render_dataset_explorer()


if __name__ == "__main__":
    main()
