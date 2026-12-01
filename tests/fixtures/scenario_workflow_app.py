"""Offline Streamlit fixture: all LLM responses are local constants."""

from types import SimpleNamespace
from unittest.mock import Mock
import pandas as pd
from streamlit_app.scenario_workflow import render_scenario_workflow

client = Mock()
client.get_response.return_value = (
    '{"Classification":1,"Reasoning":"test"}',
    SimpleNamespace(total_tokens=12, prompt_tokens=8, completion_tokens=4),
)
app = SimpleNamespace(
    data=pd.DataFrame({"question": ["question A", "question B"], "human": [0, 1]}),
    selected_columns=["question"],
    annotation_columns=["human"],
    column_renames={},
    column_descriptions={},
    selected_fields=["Classification", "Reasoning"],
    field_enums={"Classification": [0, 1]},
    primary_label_field="Classification",
    null_fields_when_primary={},
    codebook="Codebook",
    examples="",
    selected_provider="openai",
    selected_model="offline_mock",
    temperature=0.0,
    max_tokens=1000,
    llm_client=client,
    evaluation_mappings=[
        {
            "id": "classification",
            "name": "Classification",
            "llm_field": "Classification",
            "human_columns": ["human"],
            "label_type": "Integer",
            "kappa_weights": None,
            "kripp_level_of_measurement": "nominal",
        }
    ],
)
render_scenario_workflow(app)
