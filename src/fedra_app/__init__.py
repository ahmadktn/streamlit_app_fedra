# FEDRA Core Package for Streamlit Application
from fedra_app.pipeline import (
    train_suite_models,
    predict_single_student,
    predict_batch,
    get_csv_template,
    get_sample_dataframe,
    assign_recommendation,
    evaluate_models_by_year,
    evaluate_models_for_department,
    get_faculty_for_department,
    get_department_max_years,
    FACULTIES,
    STATES,
    FACULTY_DEPARTMENTS_MAP,
    ALL_DEPARTMENTS
)

