import streamlit as st
import sys
import os

# Ensure src directory is in python path
src_dir = os.path.join(os.path.dirname(__file__), "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from fedra_app.pipeline import (
    STREAMS,
    STREAM_COURSES_MAP,
    ALL_COURSES,
    get_stream_for_course
)

st.set_page_config(
    page_title="FEDRA 3.0: Student Dropout & Fairness Suite",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global Course Scoping in Sidebar (Stream-wise Indian academic format)
def _clamp_course_scope():
    """Reset the active course when the stream filter changes to a stream
    that does not contain it, so scope stays consistent across pages."""
    stream = st.session_state.get("sidebar_scope_stream", "All Streams")
    courses = (
        STREAM_COURSES_MAP.get(stream, ALL_COURSES)
        if stream != "All Streams" else ALL_COURSES
    )
    current = st.session_state.get("active_course", "All Courses (Overview)")
    if current != "All Courses (Overview)" and current not in courses:
        st.session_state["active_course"] = "All Courses (Overview)"
        st.session_state["sidebar_active_course"] = "All Courses (Overview)"


with st.sidebar:
    st.markdown("### Course Scope")
    st.caption("Isolate analysis to one academic course across all pages.")

    scope_stream = st.selectbox(
        "Filter by Stream",
        ["All Streams"] + STREAMS,
        index=0,
        key="sidebar_scope_stream",
        on_change=_clamp_course_scope
    )

    if scope_stream != "All Streams":
        course_options = STREAM_COURSES_MAP.get(scope_stream, ALL_COURSES)
    else:
        course_options = ALL_COURSES

    full_scope_options = ["All Courses (Overview)"] + course_options

    if "active_course" not in st.session_state:
        st.session_state["active_course"] = "Computer Science"

    # Safety net for course scopes set outside this widget (e.g. defaults or
    # other pages): clamp into the current stream's options.
    current_course = st.session_state["active_course"]
    if current_course != "All Courses (Overview)" and current_course not in full_scope_options:
        st.session_state["active_course"] = "All Courses (Overview)"
        st.session_state["sidebar_active_course"] = "All Courses (Overview)"
        current_course = st.session_state["active_course"]
    current_idx = full_scope_options.index(current_course)
    
    selected_course = st.selectbox(
        "Active Course",
        full_scope_options,
        index=current_idx,
        key="sidebar_active_course"
    )
    st.session_state["active_course"] = selected_course
    
    if selected_course != "All Courses (Overview)":
        parent_stream = get_stream_for_course(selected_course)
        st.info(f"Focused Program: {selected_course}\n\nStream: {parent_stream}")
    else:
        st.caption("University overview mode. Select a specific course above to isolate its cohort.")
        
    st.divider()

# Multi-Page Navigation with Material Symbols
nav = st.navigation(
    [
        st.Page(
            "app_pages/cohort_monitor.py",
            title="Cohort early warning",
            icon=":material/analytics:",
            default=True
        ),
        st.Page(
            "app_pages/batch_prediction.py",
            title="Batch CSV prediction",
            icon=":material/upload_file:"
        ),
        st.Page(
            "app_pages/student_simulator.py",
            title="Student risk simulator",
            icon=":material/person_search:"
        ),
        st.Page(
            "app_pages/eda_patterns.py",
            title="EDA & risk patterns",
            icon=":material/insights:"
        ),
        st.Page(
            "app_pages/model_benchmarks.py",
            title="Model benchmarks & lab",
            icon=":material/speed:"
        ),
        st.Page(
            "app_pages/fairness_audit.py",
            title="Fairness audit & mitigation",
            icon=":material/balance:"
        ),
    ],
    position="sidebar"
)

nav.run()
