import sys
import importlib
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, average_precision_score

src_path = str(Path(__file__).resolve().parent.parent / "src")
if src_path not in sys.path:
    sys.path.insert(0, src_path)

import fedra_app.pipeline
import fedra_app.visualizations
importlib.reload(fedra_app.pipeline)
importlib.reload(fedra_app.visualizations)

from fedra_app.pipeline import (
    train_suite_models,
    evaluate_models_by_year,
    evaluate_models_for_department,
    get_course_max_years,
    get_stream_for_course,
    STREAMS,
    STREAM_COURSES_MAP,
    ALL_COURSES
)
from fedra_app.visualizations import (
    plot_roc_curves,
    plot_pr_curves,
    plot_calibration_curves,
    plot_confusion_matrix_heatmap,
    plot_model_comparison_bars,
    plot_year_performance_comparison
)

global_course = st.session_state.get("active_course", "All Courses (Overview)")

st.header("Model benchmarks & threshold lab (Nigerian Cohort)", anchor=False)
st.caption("Benchmark candidate models on the 50,150-student Nigerian university cohort (5.0 GPA scale), inspect cross-year generalizability across program levels, trade-offs across decision thresholds, and probability calibration.")

artifacts = train_suite_models()

# Automatic Course & Program-Duration Scope (Synced with Sidebar)
with st.container(border=True):
    sc_col0, sc_col1, sc_col2 = st.columns([1.0, 1.2, 1.6])
    default_stream_idx = 0
    if global_course != "All Courses (Overview)":
        p_stream = get_stream_for_course(global_course)
        if p_stream in STREAMS:
            default_stream_idx = STREAMS.index(p_stream) + 1

    with sc_col0:
        bench_stream = st.selectbox(
            "Benchmark Stream",
            ["All Streams"] + STREAMS,
            index=default_stream_idx,
            help="Narrows the Benchmark Course Scope to the selected stream. Syncs with the sidebar Course Scope."
        )

    if bench_stream != "All Streams":
        bench_stream_courses = STREAM_COURSES_MAP.get(bench_stream, ALL_COURSES)
    else:
        bench_stream_courses = ALL_COURSES

    course_choices = ["All Courses (Overview)"] + bench_stream_courses
    default_course_idx = course_choices.index(global_course) if global_course in course_choices else 0

    with sc_col1:
        selected_course = st.selectbox(
            "Benchmark Course Scope",
            course_choices,
            index=default_course_idx,
            help="Courses are filtered under the Benchmark Stream. Program duration (4 or 5 years) is detected automatically."
        )

    is_course_scoped = selected_course != "All Courses (Overview)"
    selected_max_yr = get_course_max_years(selected_course)

    with sc_col2:
        if is_course_scoped:
            parent_stream = get_stream_for_course(selected_course)
            st.info(f"Active Scope: {selected_course} ({parent_stream}) | Auto-detected {selected_max_yr}-Year Program (Year 1 - Year {selected_max_yr})")
        else:
            st.info(f"Active Scope: University-Wide Overview | {selected_max_yr}-Year Span (Year 1 - Year {selected_max_yr})")

with st.spinner("Evaluating course-scoped benchmarks..."):
    eval_dict, yte, scope_meta = evaluate_models_for_department(
        artifacts=artifacts,
        department=selected_course,
        max_year=selected_max_yr
    )

scope_title = f"{selected_course}, N={len(yte):,}" if is_course_scoped else f"Pristine Test Cohort, N={len(yte):,}"

# 1. Performance Summary Table
with st.container(border=True):
    st.subheader(f"Performance summary table ({scope_title})", anchor=False)
    
    summary_rows = []
    for m_name, res in eval_dict.items():
        summary_rows.append({
            'Model': m_name,
            'Calibrated Threshold': res['threshold'],
            'Accuracy': res['accuracy'],
            'Precision': res['precision'],
            'Recall (Sensitivity)': res['recall'],
            'F1-Score': res['f1'],
            'ROC-AUC': res['auc'],
            'Brier Score': res.get('brier', 0.05)
        })
    summary_df = pd.DataFrame(summary_rows).set_index('Model')
    
    st.dataframe(
        summary_df,
        width='stretch',
        column_config={
            "Calibrated Threshold": st.column_config.NumberColumn(format="%.2f"),
            "Accuracy": st.column_config.ProgressColumn(format="%.3f", min_value=0.5, max_value=1.0),
            "Precision": st.column_config.NumberColumn(format="%.3f"),
            "Recall (Sensitivity)": st.column_config.NumberColumn(format="%.3f"),
            "F1-Score": st.column_config.NumberColumn(format="%.4f"),
            "ROC-AUC": st.column_config.ProgressColumn(format="%.4f", min_value=0.7, max_value=1.0),
            "Brier Score": st.column_config.NumberColumn(format="%.4f")
        }
    )
    
    st.divider()
    st.markdown(f"##### Model Performance Benchmarks Comparison ({selected_course if is_course_scoped else 'All Courses'})")
    fig_comp = plot_model_comparison_bars(eval_dict)
    st.plotly_chart(fig_comp, width='stretch')

# ==============================================================================
# 2. CROSS-YEAR COMPARATIVE PERFORMANCE BENCHMARK (DYNAMIC 4- OR 5-YEAR)
# ==============================================================================
# with st.container(border=True):
#     yr_range_label = f"Year 1 – Year {selected_max_yr}"
#     course_sub_label = f" — {selected_course}" if is_course_scoped else ""
#     st.subheader(f"Cross-Year Comparative Analysis (Academic Stages {yr_range_label}{course_sub_label})", anchor=False)
#     st.markdown(
#         f"Student attrition risks evolve across academic levels. "
#         f"This comparative analysis benchmarks FEDRA 3.0 detection sensitivity, triage precision, and overall reliability "
#         f"across **{selected_max_yr} academic years (Year 1 through Year {selected_max_yr})**"
#         + (f" for **{selected_course}**." if is_course_scoped else " across the university cohort.")
#     )
    
#     with st.spinner("Evaluating cross-year performance metrics..."):
#         df_years = evaluate_models_by_year(
#             artifacts=artifacts,
#             department=selected_course if is_course_scoped else None,
#             max_year=selected_max_yr
#         )
        
#     col_y_chart, col_y_tbl = st.columns([1.3, 1.2])
    
#     with col_y_chart:
#         fig_years = plot_year_performance_comparison(
#             df_years,
#             department=selected_course if is_course_scoped else None
#         )
#         if fig_years is not None:
#             st.plotly_chart(fig_years, width='stretch')
#         else:
#             st.warning("No year-level records available for the selected course.")
        
#     with col_y_tbl:
#         st.markdown("##### Year-by-Year Performance Metrics")
#         st.dataframe(
#             df_years,
#             width='stretch',
#             column_config={
#                 "Year": st.column_config.NumberColumn("Level", format="Year %d"),
#                 "Academic_Stage": st.column_config.TextColumn("Stage"),
#                 "Enrolled_N": st.column_config.NumberColumn("Enrolled", format="%d"),
#                 "Attrition_Rate_Pct": st.column_config.NumberColumn("Attrition", format="%.1f%%"),
#                 "Accuracy": st.column_config.NumberColumn("Accuracy", format="%.3f"),
#                 "Precision": st.column_config.NumberColumn("Precision", format="%.3f"),
#                 "Recall": st.column_config.NumberColumn("Recall", format="%.3f"),
#                 "F1_Score": st.column_config.NumberColumn("F1", format="%.4f"),
#                 "ROC_AUC": st.column_config.NumberColumn("ROC-AUC", format="%.4f"),
#                 "Brier_Score": st.column_config.NumberColumn("Brier", format="%.4f")
#             },
#             hide_index=True
#         )
        
#         if not df_years.empty:
#             min_rec = df_years['Recall'].min() * 100
#             y1_attr = df_years.loc[df_years['Year'] == df_years['Year'].min(), 'Attrition_Rate_Pct'].iloc[0]
#             yn_yr = int(df_years['Year'].max())
#             yn_attr = df_years.loc[df_years['Year'] == yn_yr, 'Attrition_Rate_Pct'].iloc[0]
#             peak_row = df_years.loc[df_years['Attrition_Rate_Pct'].idxmax()]
#             st.info(
#                 f"Key Findings Across {selected_max_yr} Academic Years"
#                 + (f" ({selected_course}):\n" if is_course_scoped else ":\n")
#                 + f"- Consistent Sensitivity: FEDRA 3.0 maintains Recall >= {min_rec:.1f}% across all {len(df_years)} levels ({yr_range_label}).\n"
#                 + f"- Peak Attrition Stage: Year {int(peak_row['Year'])} shows the highest attrition at {peak_row['Attrition_Rate_Pct']:.1f}%.\n"
#                 + f"- Entry vs. Final Year: Year 1 attrition is {y1_attr:.1f}% compared to {yn_attr:.1f}% in Year {yn_yr}."
#             )

# 3. Diagnostic Visualizations (ROC, PR, Reliability Curves)
with st.container(border=True):
    st.subheader(f"Model Diagnostic Curves & Discrimination Power ({scope_title})", anchor=False)
    st.caption("Inspect trade-offs across all operating thresholds, comparing sensitivity, precision, and probability calibration.")
    
    tab_roc, tab_pr, tab_calib = st.tabs([
        "ROC Curves (Discrimination)",
        "Precision-Recall Curves (Early Warning)",
        "Calibration & Reliability Curves"
    ])
    
    with tab_roc:
        col_roc_c, col_roc_t = st.columns([1.3, 0.9])
        with col_roc_c:
            fig_roc = plot_roc_curves(eval_dict, yte)
            st.plotly_chart(fig_roc, width='stretch')
        with col_roc_t:
            st.markdown("##### Discrimination & AUC Audit Data")
            roc_data = []
            for m_name, res in eval_dict.items():
                auc_v = res['auc']
                gini = 2 * auc_v - 1
                roc_data.append({
                    'Model': m_name,
                    'ROC-AUC': auc_v,
                    'Gini Coefficient': gini,
                    'Discrimination Tier': 'Exceptional (>=0.95)' if auc_v>=0.95 else ('Excellent (>=0.90)' if auc_v>=0.90 else 'Acceptable')
                })
            df_roc_tbl = pd.DataFrame(roc_data).sort_values(by='ROC-AUC', ascending=False)
            st.dataframe(
                df_roc_tbl,
                column_config={
                    "ROC-AUC": st.column_config.ProgressColumn(format="%.4f", min_value=0.5, max_value=1.0),
                    "Gini Coefficient": st.column_config.NumberColumn(format="%.4f")
                },
                hide_index=True,
                width='stretch'
            )
            st.caption("FEDRA 3.0 Ensemble combines gradient boosted decision boundaries with calibrated margins to optimize the overall area under the ROC curve.")

    with tab_pr:
        col_pr_c, col_pr_t = st.columns([1.3, 0.9])
        with col_pr_c:
            fig_pr = plot_pr_curves(eval_dict, yte)
            st.plotly_chart(fig_pr, width='stretch')
        with col_pr_t:
            st.markdown("##### Precision-Recall Benchmark Data")
            base_prev = float(np.mean(yte))
            pr_data = []
            for m_name, res in eval_dict.items():
                p_test = res.get('p_test')
                ap = average_precision_score(yte, p_test) if p_test is not None else res['f1']
                lift = ap / base_prev
                pr_data.append({
                    'Model': m_name,
                    'PR-AUC (Avg Precision)': ap,
                    'Lift vs Baseline': f"{lift:.2f}×",
                    'F1 @ Calibrated Th': res['f1']
                })
            df_pr_tbl = pd.DataFrame(pr_data).sort_values(by='PR-AUC (Avg Precision)', ascending=False)
            st.dataframe(
                df_pr_tbl,
                column_config={
                    "PR-AUC (Avg Precision)": st.column_config.ProgressColumn(format="%.4f", min_value=0.4, max_value=1.0),
                    "F1 @ Calibrated Th": st.column_config.NumberColumn(format="%.4f")
                },
                hide_index=True,
                width='stretch'
            )
            st.caption(f"Baseline student attrition rate in test cohort is {base_prev:.1%}. PR-AUC directly measures ability to catch at-risk students with minimal false alarms.")

    with tab_calib:
        col_cal_c, col_cal_t = st.columns([1.3, 0.9])
        with col_cal_c:
            fig_calib = plot_calibration_curves(eval_dict, yte)
            st.plotly_chart(fig_calib, width='stretch')
        with col_cal_t:
            st.markdown("##### Probability Calibration & Brier Score Data")
            cal_data = []
            for m_name in ['Random Forest', 'CatBoost', 'FEDRA 3.0']:
                if m_name in eval_dict:
                    brier = eval_dict[m_name].get('brier', 0.0)
                    cal_data.append({
                        'Model': m_name,
                        'Brier Score Loss': brier,
                        'Reliability Quality': 'Superior (< 0.05)' if brier < 0.05 else 'Acceptable'
                    })
            df_cal_tbl = pd.DataFrame(cal_data).sort_values(by='Brier Score Loss', ascending=True)
            st.dataframe(
                df_cal_tbl,
                column_config={
                    "Brier Score Loss": st.column_config.NumberColumn(format="%.4f")
                },
                hide_index=True,
                width='stretch'
            )
            st.caption("Lower Brier score indicates that model probabilities closely reflect true empirical frequencies, critical for risk tier confidence.")

# 4. Interactive Threshold Laboratory
with st.container(border=True):
    st.subheader("Interactive decision threshold laboratory", anchor=False)
    st.caption("Observe how shifting the classification cutoff trades off False Negatives (missed failing students) against False Positives (false alarms).")
    
    col_ctrl, col_cm, col_res = st.columns([1, 1.2, 0.9])
    
    with col_ctrl:
        selected_model = st.selectbox(
            "Select model to test",
            list(eval_dict.keys()),
            index=list(eval_dict.keys()).index('FEDRA 3.0') if 'FEDRA 3.0' in eval_dict else 0
        )
        base_th = eval_dict[selected_model]['threshold']
        test_probas = eval_dict[selected_model]['p_test']
        
        dynamic_th = st.slider(
            "Decision threshold cutoff",
            min_value=0.15,
            max_value=0.85,
            value=float(base_th),
            step=0.01,
            help="Probabilities greater than or equal to this cutoff are classified as At-Risk"
        )
        
        dyn_preds = (test_probas >= dynamic_th).astype(int)
        dyn_acc = accuracy_score(yte, dyn_preds)
        dyn_prec = precision_score(yte, dyn_preds, zero_division=0)
        dyn_rec = recall_score(yte, dyn_preds, zero_division=0)
        dyn_f1 = f1_score(yte, dyn_preds, zero_division=0)

    cm = confusion_matrix(yte, dyn_preds)
    tn, fp, fn, tp = cm.ravel()
    total_test = tn + fp + fn + tp

    with col_cm:
        # Both Heatmap AND Numerical Matrix Dataframe
        fig_cm = plot_confusion_matrix_heatmap(cm, threshold=dynamic_th)
        st.plotly_chart(fig_cm, width='stretch')

    with col_res:
        st.markdown("**Resulting metrics & error rates**")
        st.metric("Recall (Sensitivity)", f"{dyn_rec:.1%}", f"{tp:,} caught", border=True)
        st.metric("Precision (PPV)", f"{dyn_prec:.1%}", f"{fp:,} false alarms", border=True)
        st.metric("F1-score", f"{dyn_f1:.4f}", border=True)
        
    st.divider()
    
    # Detailed Accompanying Numerical Contingency Table
    st.markdown("##### Detailed Contingency Table & Diagnostic Breakdown")
    
    col_cm_df, col_diag_df = st.columns(2)
    with col_cm_df:
        st.markdown(f"**Numerical Confusion Matrix (N = {total_test:,})**")
        cm_df = pd.DataFrame(
            [
                [f"{tn:,} ({tn/total_test:.1%})", f"{fp:,} ({fp/total_test:.1%})"],
                [f"{fn:,} ({fn/total_test:.1%})", f"{tp:,} ({tp/total_test:.1%})"]
            ],
            index=['Actual Retained (0)', 'Actual Attrition (1)'],
            columns=['Predicted Retained (0)', 'Predicted At-Risk (1)']
        )
        st.dataframe(cm_df, width='stretch')
        st.caption(f"Caught at-risk students: **{tp:,}** | Missed at-risk (FN): **{fn:,}** | False alarms (FP): **{fp:,}**")

    with col_diag_df:
        st.markdown("**Diagnostic Rate Breakdown**")
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        diag_df = pd.DataFrame([
            {'Metric': 'True Positive Rate (Sensitivity)', 'Value': f"{dyn_rec:.2%}", 'Interpretation': 'At-risk students correctly flagged'},
            {'Metric': 'True Negative Rate (Specificity)', 'Value': f"{spec:.2%}", 'Interpretation': 'Retained students correctly cleared'},
            {'Metric': 'False Positive Rate (Type I Error)', 'Value': f"{fp/(tn+fp):.2%}", 'Interpretation': 'False alarm rate on thriving students'},
            {'Metric': 'False Negative Rate (Type II Error)', 'Value': f"{fn/(tp+fn):.2%}", 'Interpretation': 'Missed dropouts (dangerous)'},
            {'Metric': 'Positive Predictive Value (Precision)', 'Value': f"{dyn_prec:.2%}", 'Interpretation': 'Advisor triage precision quality'}
        ])
        st.dataframe(diag_df, hide_index=True, width='stretch')


