import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

src_path = str(Path(__file__).resolve().parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from fedra_app.pipeline import (
    train_suite_models,
    STREAMS,
    STREAM_COURSES_MAP,
    STREAM_FACULTIES_MAP,
    FACULTY_TO_STREAM,
    ALL_COURSES,
    get_stream_for_course,
    get_course_max_years,
    format_recommendation_display
)
from fedra_app.visualizations import (
    plot_cohort_risk_histogram,
    plot_stream_risk_breakdown,
    plot_course_risk_bars
)

# Synchronize with global sidebar course scope
global_course = st.session_state.get("active_course", "All Courses (Overview)")

if global_course != "All Courses (Overview)":
    parent_stream = get_stream_for_course(global_course)
    st.header(f"Cohort Early Warning Monitor: {global_course}", anchor=False)
    st.caption(f"Isolated course-wise risk triage for {global_course} ({parent_stream}). Early-warning dynamics calibrated to program-specific baselines.")
else:
    st.header("Cohort Early Warning Monitor (University-Wide)", anchor=False)
    st.caption("Institutional failure and dropout risk triage across all streams (N=50,150). Select a course in the sidebar to isolate program risks.")

with st.spinner("Loading student cohort and triage distributions..."):
    artifacts = train_suite_models()

df = artifacts['data']['df'].copy()
th_fedra = artifacts['eval']['FEDRA 3.0']['threshold']

# Initial course isolation from global scope
if global_course != "All Courses (Overview)" and 'Department' in df.columns:
    base_df = df[df['Department'] == global_course].copy()
else:
    base_df = df.copy()

# ==============================================================================
# 1. FILTERS & SUBGROUP SELECTION
# ==============================================================================
with st.expander("Filter Cohort Records", expanded=True):
    f_c1, f_c2, f_c3, f_c4 = st.columns(4)
    with f_c1:
        default_stream_idx = 0
        if global_course != "All Courses (Overview)":
            p_stream = get_stream_for_course(global_course)
            if p_stream in STREAMS:
                default_stream_idx = STREAMS.index(p_stream) + 1
        selected_stream = st.selectbox(
            "Stream Filter",
            ["All Streams"] + STREAMS,
            index=default_stream_idx
        )
    with f_c2:
        if selected_stream != "All Streams":
            available_courses = STREAM_COURSES_MAP.get(selected_stream, ALL_COURSES)
        else:
            available_courses = ALL_COURSES
            
        course_options_local = ["All Courses"] + available_courses
        default_course_idx = 0
        if global_course != "All Courses (Overview)" and global_course in course_options_local:
            default_course_idx = course_options_local.index(global_course)
            
        selected_course = st.selectbox(
            "Course Filter",
            course_options_local,
            index=default_course_idx
        )
    with f_c3:
        course_max_yr = get_course_max_years(selected_course)
        year_options = ["All Years"] + [f"Year {y}" for y in range(1, course_max_yr + 1)]
        selected_year_str = st.selectbox("Year of Study", year_options, index=0)
    with f_c4:
        selected_priority = st.multiselect(
            "Intervention Priority",
            ["Critical Priority", "Moderate Risk", "On Track"],
            default=["Critical Priority", "Moderate Risk", "On Track"]
        )

# Filter logic
filtered_df = df.copy()
if selected_priority:
    filtered_df = filtered_df[filtered_df['Intervention_Priority'].isin(selected_priority)]
if selected_stream != "All Streams":
    filtered_df = filtered_df[filtered_df['Faculty'].isin(STREAM_FACULTIES_MAP[selected_stream])]
if selected_course != "All Courses" and 'Department' in filtered_df.columns:
    filtered_df = filtered_df[filtered_df['Department'] == selected_course]
    if 'YearOfStudy' in filtered_df.columns:
        filtered_df = filtered_df[pd.to_numeric(filtered_df['YearOfStudy'], errors='coerce') <= course_max_yr]
if selected_year_str != "All Years" and 'YearOfStudy' in filtered_df.columns:
    year_val = selected_year_str.split()[1] # extracts '1', '2', etc.
    filtered_df = filtered_df[filtered_df['YearOfStudy'].astype(str) == year_val]

# ==============================================================================
# 2. DYNAMIC KPI ROW (COMPUTED ON FILTERED COURSE COHORT)
# ==============================================================================
total_students = len(filtered_df)
at_risk_count = int(filtered_df['Predicted_At_Risk'].sum()) if total_students > 0 else 0
at_risk_pct = (at_risk_count / total_students * 100) if total_students > 0 else 0.0
critical_count = int((filtered_df['Intervention_Priority'] == 'Critical Priority').sum()) if total_students > 0 else 0
critical_pct = (critical_count / total_students * 100) if total_students > 0 else 0.0
avg_gpa = float(filtered_df['GPA'].mean()) if total_students > 0 else 0.0

scope_label = selected_course if selected_course != "All Courses" else (global_course if global_course != "All Courses (Overview)" else "All Enrolled Students")

st.markdown(f"##### Key Risk Metrics: {scope_label}")
with st.container(horizontal=True):
    st.metric("Total Enrolled Cohort", f"{total_students:,}", f"Scope: {scope_label}", border=True)
    st.metric("At-Risk Students Flagged", f"{at_risk_count:,}", f"{at_risk_pct:.1f}% of cohort", delta_color="inverse", border=True)
    st.metric("Critical Priority Alerts", f"{critical_count:,}", f"{critical_pct:.1f}% critical", delta_color="inverse", border=True)
    st.metric("Cohort Average GPA", f"{avg_gpa:.2f} / 5.0", "5.0 GPA Scale (Cohort)", border=True)

st.divider()

# ==============================================================================
# 3. VISUAL DISTRIBUTION & BREAKDOWN CHARTS
# ==============================================================================
active_cohort = filtered_df if len(filtered_df) > 0 else df
tab_dist, tab_stream, tab_course = st.tabs(["Cohort risk distribution", "Stream risk ranking", "Course risk ranking"])

with tab_dist:
    fig_hist = plot_cohort_risk_histogram(active_cohort, threshold=th_fedra)
    st.plotly_chart(fig_hist, width='stretch')
    
    st.markdown("**Risk Tier Breakdown Table**")
    tier_summary = active_cohort.groupby('Intervention_Priority').agg(
        Students=('StudentID', 'count'),
        Mean_GPA=('GPA', 'mean'),
        Mean_Attendance=('AttendanceRate', 'mean'),
        Mean_Risk_Score=('Risk_Score_Pct', 'mean')
    ).reset_index()
    tier_summary['Cohort_Share'] = (tier_summary['Students'] / len(active_cohort)) * 100
    
    st.dataframe(
        tier_summary,
        column_config={
            "Intervention_Priority": "Triage Priority Tier",
            "Students": st.column_config.NumberColumn("Students (N)", format="%d"),
            "Cohort_Share": st.column_config.NumberColumn("Share (%)", format="%.1f%%"),
            "Mean_GPA": st.column_config.NumberColumn("Avg GPA", format="%.2f"),
            "Mean_Attendance": st.column_config.NumberColumn("Avg Attendance", format="%.1f%%"),
            "Mean_Risk_Score": st.column_config.NumberColumn("Avg Risk", format="%.1f%%")
        },
        hide_index=True,
        width='stretch'
    )
    
with tab_stream:
    fig_stream = plot_stream_risk_breakdown(active_cohort)
    st.plotly_chart(fig_stream, width='stretch')
    
    st.markdown("**Stream Risk Data Leaderboard**")
    stream_tbl = active_cohort.copy()
    stream_tbl['Faculty'] = stream_tbl['Faculty'].map(FACULTY_TO_STREAM).fillna(stream_tbl['Faculty'])
    stream_tbl = stream_tbl.groupby('Faculty').agg(
        Students=('StudentID', 'count'),
        Mean_Risk=('Risk_Score_Pct', 'mean'),
        At_Risk_Students=('Predicted_At_Risk', lambda x: int(x.sum())),
        Mean_GPA=('GPA', 'mean')
    ).reset_index().sort_values(by='Mean_Risk', ascending=False)
    stream_tbl['At_Risk_Rate'] = (stream_tbl['At_Risk_Students'] / stream_tbl['Students']) * 100
    
    st.dataframe(
        stream_tbl,
        column_config={
            "Faculty": "Stream",
            "Students": st.column_config.NumberColumn("Enrolled (N)", format="%d"),
            "Mean_Risk": st.column_config.ProgressColumn("Mean Risk (%)", format="%.1f%%", min_value=0, max_value=80),
            "At_Risk_Students": st.column_config.NumberColumn("Flagged At-Risk", format="%d"),
            "At_Risk_Rate": st.column_config.NumberColumn("At-Risk Rate (%)", format="%.1f%%"),
            "Mean_GPA": st.column_config.NumberColumn("Avg GPA", format="%.2f")
        },
        hide_index=True,
        width='stretch'
    )

with tab_course:
    if 'Department' in active_cohort.columns and active_cohort['Department'].nunique() > 1:
        fig_course = plot_course_risk_bars(active_cohort, selected_course=selected_course if selected_course != "All Courses" else None, max_courses=12)
        if fig_course:
            st.plotly_chart(fig_course, width='stretch')
            
        st.markdown("**Course Risk Data Leaderboard**")
        course_tbl = active_cohort.groupby('Department').agg(
            Students=('StudentID', 'count'),
            Mean_Risk=('Risk_Score_Pct', 'mean'),
            At_Risk_Students=('Predicted_At_Risk', lambda x: int(x.sum())),
            Mean_GPA=('GPA', 'mean')
        ).reset_index().sort_values(by='Mean_Risk', ascending=False)
        course_tbl['At_Risk_Rate'] = (course_tbl['At_Risk_Students'] / course_tbl['Students']) * 100
        
        st.dataframe(
            course_tbl.head(20),
            column_config={
                "Department": "Course",
                "Students": st.column_config.NumberColumn("Enrolled (N)", format="%d"),
                "Mean_Risk": st.column_config.ProgressColumn("Mean Risk (%)", format="%.1f%%", min_value=0, max_value=80),
                "At_Risk_Students": st.column_config.NumberColumn("Flagged At-Risk", format="%d"),
                "At_Risk_Rate": st.column_config.NumberColumn("At-Risk Rate (%)", format="%.1f%%"),
                "Mean_GPA": st.column_config.NumberColumn("Avg GPA", format="%.2f")
            },
            hide_index=True,
            width='stretch'
        )
    else:
        course_name = selected_course if selected_course != "All Courses" else "the selected course"
        st.info(f"Currently focused on **{course_name}** ({len(active_cohort):,} students). Select 'All Courses' to view cross-course comparisons.")


# 3. Triage Queue Table
with st.container(border=True):
    st.subheader(f"Filtered student intervention queue ({len(filtered_df):,} students)", anchor=False)
    
    display_cols = [
        'StudentID', 'Faculty', 'Department', 'YearOfStudy', 'State', 'Gender',
        'GPA', 'PreviousSemesterGPA', 'GPA_Momentum', 'AttendanceRate', 'TuitionPaid',
        'Risk_Score_Pct', 'Intervention_Priority', 'Actionable_Recommendation'
    ]
    # Filter columns that exist
    actual_cols = [c for c in display_cols if c in filtered_df.columns]
    queue_df = filtered_df[actual_cols].head(500).copy()
    if 'Faculty' in queue_df.columns:
        queue_df['Faculty'] = queue_df['Faculty'].map(FACULTY_TO_STREAM).fillna(queue_df['Faculty'])
    if 'Actionable_Recommendation' in queue_df.columns:
        queue_df['Actionable_Recommendation'] = queue_df['Actionable_Recommendation'].map(format_recommendation_display)
    
    st.dataframe(
        queue_df,
        column_config={
            "Faculty": "Academic Stream",
            "Department": "Course / Program",
            "Risk_Score_Pct": st.column_config.ProgressColumn(
                "Risk probability",
                format="%.1f%%",
                min_value=0.0,
                max_value=100.0,
            ),
            "GPA": st.column_config.NumberColumn("Current GPA (5.0)", format="%.2f"),
            "PreviousSemesterGPA": st.column_config.NumberColumn("Prev Sem GPA", format="%.2f"),
            "GPA_Momentum": st.column_config.NumberColumn("Δ GPA Velocity", format="%+.2f"),
            "AttendanceRate": st.column_config.NumberColumn("Attendance", format="%.1f%%"),
            "YearOfStudy": st.column_config.TextColumn("Year"),
            "TuitionPaid": st.column_config.TextColumn("Fee Status"),
            "Actionable_Recommendation": st.column_config.TextColumn("Recommended Intervention")
        },
        width='stretch',
        hide_index=True
    )
    if len(filtered_df) > 500:
        st.caption(f"Displaying top 500 of {len(filtered_df):,} matching student records for responsive rendering.")
