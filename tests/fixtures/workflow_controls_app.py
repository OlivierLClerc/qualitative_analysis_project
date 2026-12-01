"""Small offline Streamlit fixture for field/mapping controls (no model client)."""

from types import SimpleNamespace

import streamlit as st

from streamlit_app.field_selection import select_fields


app = SimpleNamespace(
    selected_fields=["Reasoning", "Clarity", "Divergence"],
    annotation_columns=["h1", "h2"],
    evaluation_mappings=[
        {
            "id": "clarity",
            "llm_field": "Clarity",
            "human_columns": ["h1"],
            "name": "Clarity",
            "label_type": "Integer",
        },
        {
            "id": "divergence",
            "llm_field": "Divergence",
            "human_columns": ["h2"],
            "name": "Divergence",
            "label_type": "Integer",
            "kappa_weights": "linear",
        },
    ],
    label_column=None,
    label_type=None,
    selected_columns=[],
    column_renames={},
    column_descriptions={},
    codebook="",
    examples="",
    selected_model="test",
    text_columns=[],
    field_types={},
    field_enums={},
)
select_fields(app)
st.json({"types": app.field_types, "gate": app.null_fields_when_primary})
