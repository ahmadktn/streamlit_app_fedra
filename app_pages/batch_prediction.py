import sys
import os
from pathlib import Path
import importlib
import streamlit as st
import pandas as pd
import numpy as np

src_path = str(Path(__file__).resolve().parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

import fedra_app.pipeline
importlib.reload(fedra_app.pipeline)

from fedra_app.pipeline import (
    train_suite_models,
    predict_batch,
    get_csv_template,
    get_sample_dataframe,
    STREAMS,
    STREAM_COURSES_MAP,
    STREAM_FACULTIES_MAP,
    FACULTY_TO_STREAM,
    ALL_COURSES,
    get_stream_for_course
)
from fedra_app.visualizations import (
    plot_batch_risk_distribution,
    plot_batch_priority_donut,
    plot_batch_stream_bars,
    plot_course_risk_bars
)

st.header("Batch student risk prediction & CSV upload", anchor=False)
st.caption("Upload institutional rosters or course-wise cohorts to run FEDRA 3.0 multi-scale ensemble attrition predictions, isolate course-level risks, and generate actionable intervention recommendations.")

with st.spinner("Initializing FEDRA 3.0 ensemble pipeline..."):
    artifacts = train_suite_models()
    th_fedra = artifacts['eval']['FEDRA 3.0']['threshold']

# Synchronize with global sidebar course scope
global_course = st.session_state.get("active_course", "All Courses (Overview)")

# ==============================================================================
# 1. TEMPLATE DOWNLOAD & SCHEMA GUIDANCE (WITH COURSE CUSTOMIZATION)
# ==============================================================================
with st.container(border=True):
    st.subheader("Course-Specific CSV Templates & Format Specification", anchor=False)
    st.markdown(
        "Download a pre-formatted template to ensure your institutional dataset matches the FEDRA 3.0 schema. "
        "Because different courses have different academic loads and risk factors, you can select your **specific course** "
        "to download a tailored blank header or sample data populated with realistic cohort student records (5.0 GPA scale)."
    )
    
    col_t_course, col_dl1, col_dl2, col_demo = st.columns([1.2, 1, 1, 1.2])

    with col_t_course:
        template_stream = st.selectbox(
            "Template Stream",
            ["All Streams"] + STREAMS,
            index=0,
            help="Narrows the template course list to the selected stream."
        )
        if template_stream != "All Streams":
            template_courses = STREAM_COURSES_MAP.get(template_stream, ALL_COURSES)
        else:
            template_courses = ALL_COURSES
        course_options_template = ["All Courses (General)"] + template_courses
        default_tpl_idx = 0
        if global_course != "All Courses (Overview)" and global_course in course_options_template:
            default_tpl_idx = course_options_template.index(global_course)
            
        course_template_choice = st.selectbox(
            "Select Course for Template",
            course_options_template,
            index=default_tpl_idx,
            help="Generates templates pre-aligned with this course's stream and benchmarks."
        )
        target_course_param = None if course_template_choice == "All Courses (General)" else course_template_choice
        
    with col_dl1:
        blank_csv = get_csv_template(sample=False, department=target_course_param)
        course_slug = course_template_choice.lower().replace(" ", "_") if target_course_param else "all_courses"
        st.download_button(
            label="Download blank template",
            data=blank_csv,
            file_name=f"fedra3_template_{course_slug}.csv",
            mime="text/csv",
            help=f"CSV containing the canonical column headers customized for {course_template_choice}.",
            width='stretch'
        )
        
    with col_dl2:
        sample_csv = get_csv_template(sample=True, department=target_course_param)
        st.download_button(
            label="Download sample data (10)",
            data=sample_csv,
            file_name=f"fedra3_sample_{course_slug}.csv",
            mime="text/csv",
            help=f"CSV with 10 representative student profiles for {course_template_choice}.",
            width='stretch'
        )
        
    with col_demo:
        demo_btn_lbl = f"Load demo ({target_course_param[:14]}..)" if target_course_param and len(target_course_param) > 16 else f"Load demo ({target_course_param or '10 students'})"
        if st.button(demo_btn_lbl, width='stretch', type="secondary"):
            st.session_state['batch_df_raw'] = get_sample_dataframe(department=target_course_param)
            st.session_state['batch_source_name'] = f"Demo ({course_template_choice})"
            if 'batch_predictions' in st.session_state:
                del st.session_state['batch_predictions']
            st.rerun()

    with st.expander("View Expected CSV Column Schema & Guidelines", expanded=False):
        c_sch1, c_sch2 = st.columns(2)
        with c_sch1:
            st.markdown("""
            **Academic & Behavioral Indicators:**
            - `StudentID`: Unique student identifier (e.g. `STU-1001`)
            - `GPA`: Current estimated GPA on a 5.0 scale (e.g. `3.45`)
            - `PreviousSemesterGPA`: Prior semester GPA on 5.0 scale (e.g. `3.20`)
            - `AttendanceRate`: Class attendance percentage `0`–`100` (e.g. `85.0` or `85%`)
            - `StudyHoursPerWeek`: Weekly independent study hours (e.g. `15`)
            - `FailedCourses`: Number of failed subjects / active backlogs (e.g. `0`, `2`)
            - `CoursesCreditLoad`: Total registered subject credit load (e.g. `18`)
            - `MentoringSessionsAttended`: Peer/faculty mentoring sessions (e.g. `2`)
            - `CounsellingVisits`: Institutional guidance visits (e.g. `0`)
            - `LibraryVisitsPerMonth`: Monthly physical/digital library visits (e.g. `4`)
            """)
        with c_sch2:
            st.markdown("""
            **Socioeconomic, Demographic & Institutional Context:**
            - `TuitionPaid`: Tuition / semester fee status (`Paid` or `Unpaid`, `1` or `0`)
            - `MonthlyAllowance`: Monthly living allowance in ₦ Naira (cohort currency, e.g. `45000` or `45k`)
            - `FundingSource`: `Self Funded`, `Government Loan`, `Partial Scholarship`, `Full Scholarship`, `Family Support`
            - `Housing`: `Off Campus` (PG / Rented), `On Campus` (Hostel), `Family Home` (Day Scholar)
            - `DistanceFromHome`: Commute distance from residence in km (e.g. `35`)
            - `Faculty`: Academic stream / faculty (e.g. `Faculty of Science`, `Faculty of Engineering`)
            - `Department`: Enrolled degree course / branch (e.g. `Computer Science`)
            - `YearOfStudy`: Academic year level (`1`, `2`, `3`, `4`, `5`)
            - `State`: State of origin in cohort data (e.g. `Lagos`, `Kano`, `Plateau`)
            - `Gender`: `Male`, `Female`
            """)
        st.caption("*Note: Missing or unrecognized columns will automatically fall back to balanced median/mode baseline values so prediction never fails.*")

st.divider()

# ==============================================================================
# 2. FILE UPLOADER & DATA PREPARATION
# ==============================================================================
st.subheader("Upload Student CSV for Prediction", anchor=False)

uploaded_file = st.file_uploader(
    "Choose a CSV file containing student records",
    type=["csv"],
    help="Upload your formatted CSV file to initiate batch scoring."
)

# Handle file upload
if uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        if 'Unnamed: 0' in raw_df.columns:
            raw_df.drop(columns=['Unnamed: 0'], inplace=True)
            
        st.session_state['batch_df_raw'] = raw_df
        st.session_state['batch_source_name'] = uploaded_file.name
        # Clear previous predictions if file changed
        if st.session_state.get('last_uploaded_name') != uploaded_file.name:
            st.session_state['last_uploaded_name'] = uploaded_file.name
            if 'batch_predictions' in st.session_state:
                del st.session_state['batch_predictions']
    except Exception as e:
        st.error(f"Error parsing CSV file: {e}")

# Check if data is loaded in session
if 'batch_df_raw' in st.session_state:
    df_current = st.session_state['batch_df_raw']
    src_name = st.session_state.get('batch_source_name', 'Uploaded File')
    
    st.info(f"Loaded dataset: {src_name} | {len(df_current):,} student records detected across {len(df_current.columns)} columns.")
    
    with st.expander("Preview Raw Uploaded Data (First 5 Rows)", expanded=False):
        st.dataframe(df_current.head(5), width='stretch')

    # Course Isolation Control
    courses_found = sorted([str(d) for d in df_current['Department'].dropna().unique() if str(d).strip() != '']) if 'Department' in df_current.columns else []
    
    with st.container(border=True):
        st.subheader("Course Isolation & Focus Analysis", anchor=False)
        st.markdown(
            "Different courses possess distinct grading curves, subject credit loads, and dropout dynamics. "
            "To isolate course-wise risk profiles and avoid confounding effects across disparate programs, "
            "select **one course at a time** below for dedicated analysis, triage, and targeted export."
        )
        col_stream_sel, col_course_sel, col_course_info = st.columns([1, 1.2, 1.8])
        with col_stream_sel:
            # Cascade the course list under a stream selector; courses from the
            # uploaded file that don't map to a known stream stay available when
            # "All Streams" is chosen.
            focus_stream = st.selectbox(
                "Focus Stream",
                ["All Streams"] + STREAMS,
                index=0,
                help="Narrows the course focus list to the selected stream."
            )
        with col_course_sel:
            if courses_found:
                if focus_stream != "All Streams":
                    course_options = [
                        c for c in courses_found if get_stream_for_course(c) == focus_stream
                    ] or courses_found
                else:
                    course_options = courses_found
                course_options = ["All Courses (Overview)"] + course_options
                default_focus_idx = 0
                if global_course != "All Courses (Overview)" and global_course in course_options:
                    default_focus_idx = course_options.index(global_course)
                selected_course_focus = st.selectbox(
                    "Active Course Focus",
                    course_options,
                    index=default_focus_idx,
                    help="Courses are filtered under the Focus Stream. Isolate all downstream KPIs, risk distributions, and triage recommendations to this specific course."
                )
            else:
                selected_course_focus = "All Courses (Overview)"
                st.caption("No 'Department' column detected in dataset; analyzing complete cohort.")
        with col_course_info:
            if selected_course_focus != "All Courses (Overview)":
                course_n = int((df_current['Department'] == selected_course_focus).sum())
                st.info(f"Course Focus: Isolating {selected_course_focus} ({course_n:,} students, {course_n/len(df_current)*100:.1f}% of cohort).")
            else:
                st.info(f"Cohort Overview: Evaluating all {len(courses_found) if courses_found else 'available'} courses. Choose a specific course to isolate.")

    # Prediction Action Button
    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        run_pred = st.button("Run FEDRA 3.0 Batch Prediction", type="primary", width='stretch')
        
    with col_info:
        st.caption(f"Ensemble Models: CatBoost (w=0.45), XGBoost (w=0.45), Logistic Anchor (w=0.10) | Calibrated Cutoff: {th_fedra*100:.1f}%")
        
    if run_pred or ('batch_predictions' in st.session_state):
        if run_pred or ('batch_predictions' not in st.session_state):
            with st.spinner("Transforming features and computing multi-branch predictions..."):
                try:
                    pred_results = predict_batch(df_current, artifacts=artifacts)
                    st.session_state['batch_predictions'] = pred_results
                except Exception as ex:
                    st.error(f"Prediction failed: {ex}")
                    st.stop()
                    
        full_res_df = st.session_state['batch_predictions']
        
        # Isolate to single course if selected
        if selected_course_focus != "All Courses (Overview)" and 'Department' in full_res_df.columns:
            res_df = full_res_df[full_res_df['Department'] == selected_course_focus].copy()
            course_banner_text = f" (Isolated Course: {selected_course_focus})"
        else:
            res_df = full_res_df.copy()
            course_banner_text = ""
        
        st.divider()
        
        # ==============================================================================
        # 3. KPI SUMMARY CARDS
        # ==============================================================================
        total_n = len(res_df)
        at_risk_n = int(res_df['Predicted_At_Risk'].sum()) if total_n > 0 else 0
        at_risk_pct = (at_risk_n / total_n * 100) if total_n > 0 else 0.0
        critical_n = int((res_df['Intervention_Priority'] == 'Critical Priority').sum()) if total_n > 0 else 0
        critical_pct = (critical_n / total_n * 100) if total_n > 0 else 0.0
        avg_risk = float(res_df['Risk_Score_Pct'].mean()) if total_n > 0 else 0.0
        
        st.subheader(f"Assessment Summary & Early-Warning KPIs{course_banner_text}", anchor=False)
        
        with st.container(horizontal=True):
            st.metric("Total Records Evaluated", f"{total_n:,}", f"{selected_course_focus if selected_course_focus != 'All Courses (Overview)' else 'Full batch'}", border=True)
            st.metric(
                "Flagged At-Risk",
                f"{at_risk_n:,}",
                f"{at_risk_pct:.1f}% of cohort",
                delta_color="inverse",
                border=True
            )
            st.metric(
                "Critical Priority Alerts",
                f"{critical_n:,}",
                f"{critical_pct:.1f}% of cohort",
                delta_color="inverse",
                border=True
            )
            st.metric(
                "Cohort Mean Risk Score",
                f"{avg_risk:.1f}%",
                f"Cutoff: {th_fedra*100:.1f}%",
                delta_color="inverse",
                border=True
            )

        # ==============================================================================
        # 4. VISUAL DISTRIBUTION & BREAKDOWN CHARTS
        # ==============================================================================
        st.markdown(f"##### Risk Visualizations & Distributions{course_banner_text}")
        col_c1, col_c2 = st.columns([1.3, 1])
        
        with col_c1:
            fig_dist = plot_batch_risk_distribution(res_df, threshold=th_fedra)
            st.plotly_chart(fig_dist, width='stretch')
            
        with col_c2:
            fig_donut = plot_batch_priority_donut(res_df)
            st.plotly_chart(fig_donut, width='stretch')

        # Course Comparative Ranking Bar Chart
        if 'Department' in full_res_df.columns and full_res_df['Department'].nunique() > 1:
            fig_course_comp = plot_course_risk_bars(
                full_res_df,
                selected_course=selected_course_focus if selected_course_focus != "All Courses (Overview)" else None,
                max_courses=12
            )
            if fig_course_comp:
                st.plotly_chart(fig_course_comp, width='stretch')
        elif 'Faculty' in res_df.columns and res_df['Faculty'].nunique() > 1:
            fig_stream = plot_batch_stream_bars(res_df)
            if fig_stream:
                st.plotly_chart(fig_stream, width='stretch')

        st.divider()

        # ==============================================================================
        # 5. FILTERABLE STUDENT INTERVENTION QUEUE
        # ==============================================================================
        st.subheader(f"Scored Student Intervention Queue ({total_n:,} students){course_banner_text}", anchor=False)
        
        # Filter row
        f_col1, f_col2, f_col3 = st.columns([1, 1, 1.5])
        with f_col1:
            prio_filter = st.multiselect(
                "Filter by Triage Priority",
                ["Critical Priority", "Moderate Risk", "On Track"],
                default=["Critical Priority", "Moderate Risk", "On Track"]
            )
        with f_col2:
            stream_options = ["All Streams"] + sorted({FACULTY_TO_STREAM.get(str(x), str(x)) for x in res_df['Faculty'].dropna().unique()}) if 'Faculty' in res_df.columns else ["All Streams"]
            stream_filter = st.selectbox("Filter by Stream", stream_options)
            
        with f_col3:
            search_query = st.text_input("Search StudentID, State, Course...", placeholder="Type to filter...")

        # Apply filters
        filtered_res = res_df.copy()
        if prio_filter:
            filtered_res = filtered_res[filtered_res['Intervention_Priority'].isin(prio_filter)]
        if stream_filter != "All Streams" and 'Faculty' in filtered_res.columns:
            member_faculties = STREAM_FACULTIES_MAP.get(stream_filter, [stream_filter])
            filtered_res = filtered_res[filtered_res['Faculty'].isin(member_faculties)]
        if search_query:
            sq = search_query.strip().lower()
            mask = filtered_res.astype(str).apply(lambda row: sq in ' '.join(row).lower(), axis=1)
            filtered_res = filtered_res[mask]

        st.caption(f"Showing **{len(filtered_res):,}** of **{total_n:,}** student records.")

        display_queue_cols = [
            'StudentID', 'Faculty', 'Department', 'YearOfStudy', 'State', 'Gender',
            'GPA', 'PreviousSemesterGPA', 'GPA_Momentum', 'AttendanceRate', 'TuitionPaid',
            'Risk_Score_Pct', 'Intervention_Priority', 'Actionable_Recommendation'
        ]
        # Only select columns that exist in DataFrame
        queue_cols = [c for c in display_queue_cols if c in filtered_res.columns]
        queue_display_df = filtered_res[queue_cols].copy()
        if 'Faculty' in queue_display_df.columns:
            queue_display_df['Faculty'] = queue_display_df['Faculty'].map(FACULTY_TO_STREAM).fillna(queue_display_df['Faculty'])

        st.dataframe(
            queue_display_df,
            column_config={
                "Faculty": "Academic Stream",
                "Department": "Course / Program",
                "Risk_Score_Pct": st.column_config.ProgressColumn(
                    "Dropout Risk",
                    format="%.1f%%",
                    min_value=0.0,
                    max_value=100.0,
                ),
                "GPA": st.column_config.NumberColumn("Current GPA (5.0)", format="%.2f"),
                "PreviousSemesterGPA": st.column_config.NumberColumn("Prev Sem GPA", format="%.2f"),
                "GPA_Momentum": st.column_config.NumberColumn("Momentum", format="%+.2f"),
                "AttendanceRate": st.column_config.NumberColumn("Attendance", format="%.1f%%"),
                "YearOfStudy": st.column_config.TextColumn("Year"),
                "TuitionPaid": st.column_config.TextColumn("Fee Status"),
                "Intervention_Priority": st.column_config.TextColumn("Triage Tier"),
                "Actionable_Recommendation": st.column_config.TextColumn("Personalized Intervention Action")
            },
            width='stretch',
            hide_index=True
        )

        st.divider()

        # ==============================================================================
        # 6. DOWNLOAD SCORED PREDICTIONS (GLOBAL & COURSE-WISE)
        # ==============================================================================
        st.subheader("Export Scored Predictions", anchor=False)
        st.markdown("Export enriched predictions with calibrated risk scores, probability tiers, and actionable intervention steps as CSV.")

        if selected_course_focus != "All Courses (Overview)":
            c_exp1, c_exp2, c_exp3 = st.columns([1.2, 1, 1])
            with c_exp1:
                course_csv = res_df.to_csv(index=False).encode('utf-8')
                course_safe_name = selected_course_focus.lower().replace(" ", "_")
                st.download_button(
                    label=f"Download {selected_course_focus} Roster (CSV)",
                    data=course_csv,
                    file_name=f"fedra3_predictions_{course_safe_name}.csv",
                    mime="text/csv",
                    type="primary",
                    width='stretch'
                )
            with c_exp2:
                at_risk_df = res_df[res_df['Predicted_At_Risk'] == 1]
                at_risk_csv = at_risk_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label=f"Download At-Risk Only ({len(at_risk_df):,})",
                    data=at_risk_csv,
                    file_name=f"fedra3_predictions_{course_safe_name}_at_risk.csv",
                    mime="text/csv",
                    disabled=(len(at_risk_df) == 0),
                    width='stretch'
                )
            with c_exp3:
                full_csv = full_res_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download All Courses (CSV)",
                    data=full_csv,
                    file_name="fedra3_batch_predictions_all_courses.csv",
                    mime="text/csv",
                    width='stretch'
                )
        else:
            c_exp1, c_exp2 = st.columns(2)
            with c_exp1:
                full_csv = res_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Download Complete Scored Batch (CSV)",
                    data=full_csv,
                    file_name="fedra3_batch_predictions_full.csv",
                    mime="text/csv",
                    type="primary",
                    width='stretch'
                )
            with c_exp2:
                at_risk_df = res_df[res_df['Predicted_At_Risk'] == 1]
                at_risk_csv = at_risk_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label=f"Download Flagged At-Risk Only ({len(at_risk_df):,} Students)",
                    data=at_risk_csv,
                    file_name="fedra3_batch_predictions_at_risk_only.csv",
                    mime="text/csv",
                    disabled=(len(at_risk_df) == 0),
                    width='stretch'
                )
else:
    st.info("Please upload a student CSV file above, or click Load demo dataset to preview the batch prediction workflow.")

