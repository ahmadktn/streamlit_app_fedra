import streamlit as st
import sys
import os
from pathlib import Path

# Ensure src directory is first in python path
src_dir = str(Path(__file__).resolve().parent / "src")
if src_dir in sys.path:
    sys.path.remove(src_dir)
sys.path.insert(0, src_dir)


def _ensure_fresh_fedra_app(expected_src_dir: str) -> None:
    """Clear cached fedra_app modules if files changed on disk during an active server process."""
    expected_root = os.path.abspath(expected_src_dir)
    loaded_names = [
        name for name in list(sys.modules)
        if name == "fedra_app" or name.startswith("fedra_app.")
    ]
    if not loaded_names:
        return

    needs_refresh = False
    for name in loaded_names:
        mod = sys.modules.get(name)
        mod_file = getattr(mod, "__file__", None)
        if not mod_file or not os.path.exists(mod_file):
            needs_refresh = True
            break
        if not os.path.abspath(mod_file).startswith(expected_root):
            needs_refresh = True
            break
        if getattr(mod, "_loaded_mtime", None) != os.path.getmtime(mod_file):
            needs_refresh = True
            break

    if needs_refresh:
        for name in loaded_names:
            sys.modules.pop(name, None)


_ensure_fresh_fedra_app(src_dir)

from fedra_app.pipeline import (
    STREAMS,
    STREAM_COURSES_MAP,
    ALL_COURSES,
    get_stream_for_course
)

for _mod_name in list(sys.modules):
    if _mod_name == "fedra_app" or _mod_name.startswith("fedra_app."):
        _mod = sys.modules.get(_mod_name)
        _mod_file = getattr(_mod, "__file__", None)
        if _mod is not None and _mod_file and os.path.exists(_mod_file):
            _mod._loaded_mtime = os.path.getmtime(_mod_file)

st.set_page_config(
    page_title="FEDRA 3.0: Student Dropout & Fairness Suite",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Global Course Scoping in Sidebar (Stream-wise Indian academic format)
with st.sidebar:
    st.markdown("### Course Scope")
    st.caption("Isolate analysis to one degree course across all pages.")
    
    scope_stream = st.selectbox(
        "Filter by Academic Stream",
        ["All Streams"] + STREAMS,
        index=0,
        key="sidebar_scope_stream",
        help="Filter degree courses by broad academic stream (e.g. Engineering & Technology, Science, Commerce & Management)."
    )
    
    if scope_stream != "All Streams":
        course_options = STREAM_COURSES_MAP.get(scope_stream, ALL_COURSES)
    else:
        course_options = ALL_COURSES
        
    full_scope_options = ["All Courses (Overview)"] + course_options
    
    if "active_course" not in st.session_state:
        st.session_state["active_course"] = "Computer Science"
        
    current_course = st.session_state["active_course"]
    current_idx = full_scope_options.index(current_course) if current_course in full_scope_options else 0
    
    selected_course = st.selectbox(
        "Active Course (Degree Program)",
        full_scope_options,
        index=current_idx,
        key="sidebar_active_course"
    )
    st.session_state["active_course"] = selected_course
    
    if selected_course != "All Courses (Overview)":
        parent_stream = get_stream_for_course(selected_course)
        st.info(f"Focused Course: {selected_course}\n\nStream: {parent_stream}")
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
