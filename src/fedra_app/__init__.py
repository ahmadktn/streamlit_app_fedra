# FEDRA Core Package for Streamlit Application
from fedra_app.pipeline import (
    train_suite_models,
    predict_single_student,
    predict_batch,
    get_csv_template,
    get_sample_dataframe,
    assign_recommendation,
    format_recommendation_display,
    evaluate_models_by_year,
    evaluate_models_for_department,
    get_faculty_for_department,
    get_stream_for_course,
    get_faculties_for_stream,
    get_course_max_years,
    get_department_max_years,
    FACULTY_TO_STREAM,
    STREAMS,
    STREAM_FACULTIES_MAP,
    STREAM_COURSES_MAP,
    STATES,
    FACULTY_DEPARTMENTS_MAP,
    ALL_COURSES,
    ALL_DEPARTMENTS
)

