import pytest
import numpy as np
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_filtering import make_tools as make_filtering_tools

def test_variance_filter_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    filtering_tools = make_filtering_tools(session)
    variance_filter_tool = next(t for t in filtering_tools if t.name == "variance_filter_tool")

    result = variance_filter_tool.invoke({"threshold": 0.15})

    assert result["total_features"] == 5
    assert result["kept_features_count"] == 4
    assert result["removed_features_count"] == 1

    variances = result["variances"]
    assert variances["alpha"] == pytest.approx(1.1875, abs=1e-3)
    assert variances["gamma"] == pytest.approx(1.109375, abs=1e-3)
    assert variances["delta"] == pytest.approx(0.25, abs=1e-3)
    assert variances["beta"] == pytest.approx(0.234375, abs=1e-3)
    assert variances["always"] == pytest.approx(0.109375, abs=1e-3)

    assert "always" in result["removed_terms"]
    assert set(result["kept_terms"]) == {"alpha", "gamma", "delta", "beta"}

    stored_entry = session.results_store[result["result_id"]]
    full_report = stored_entry["full_report"]
    assert full_report is not None
    assert list(full_report.columns) == ["term", "variance"]

def test_pearson_filter_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    filtering_tools = make_filtering_tools(session)
    pearson_filter_tool = next(t for t in filtering_tools if t.name == "pearson_filter_tool")

    # Known answer #6: target_class="catB" with threshold 0.0 (unpruned correlation check)
    res_no_prune = pearson_filter_tool.invoke({"target_class": "catB", "threshold": 0.0})

    corrs = res_no_prune["correlations"]
    assert corrs["delta"] == pytest.approx(1.0000, abs=1e-3)
    assert corrs["gamma"] == pytest.approx(0.8307, abs=1e-3)
    assert corrs["always"] == pytest.approx(0.3780, abs=1e-3)
    assert corrs["alpha"] == pytest.approx(-0.6882, abs=1e-3)
    assert corrs["beta"] == pytest.approx(-0.7746, abs=1e-3)

    stored_entry = session.results_store[res_no_prune["result_id"]]
    full_report = stored_entry["full_report"]
    assert full_report is not None
    assert list(full_report.columns) == ["term", "pearson_r"]

    # Test filtering with threshold = 0.8
    res_pruned = pearson_filter_tool.invoke({"target_class": "catB", "threshold": 0.8})

    assert res_pruned["kept_features_count"] == 2
    assert set(res_pruned["kept_terms"]) == {"delta", "gamma"}
    assert res_pruned["removed_features_count"] == 3
    assert set(res_pruned["removed_terms"]) == {"alpha", "always", "beta"}

    # Verify in-place state mutation of session.feature_matrix and session.feature_names
    assert session.feature_matrix.shape[1] == 2
    assert set(session.feature_names) == {"delta", "gamma"}

def test_spearman_filter_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    dtm_tools = make_dtm_tools(session)
    build_dtm_tool = next(t for t in dtm_tools if t.name == "build_dtm_tool")
    build_dtm_tool.invoke({})

    filtering_tools = make_filtering_tools(session)
    spearman_filter_tool = next(t for t in filtering_tools if t.name == "spearman_filter_tool")

    # Known answer #6: target_class="catB" with threshold 0.0 (unpruned correlation check)
    res_no_prune = spearman_filter_tool.invoke({"target_class": "catB", "threshold": 0.0})

    corrs = res_no_prune["correlations"]
    assert corrs["delta"] == pytest.approx(1.0000, abs=1e-3)
    assert corrs["gamma"] == pytest.approx(0.9363, abs=1e-3)
    assert corrs["always"] == pytest.approx(0.3780, abs=1e-3)
    assert corrs["alpha"] == pytest.approx(-0.7500, abs=1e-3)
    assert corrs["beta"] == pytest.approx(-0.7746, abs=1e-3)

    stored_entry = session.results_store[res_no_prune["result_id"]]
    full_report = stored_entry["full_report"]
    assert full_report is not None
    assert list(full_report.columns) == ["term", "spearman_r"]

    # Test filtering with threshold = 0.8
    res_pruned = spearman_filter_tool.invoke({"target_class": "catB", "threshold": 0.8})

    assert res_pruned["kept_features_count"] == 2
    assert set(res_pruned["kept_terms"]) == {"delta", "gamma"}
    assert res_pruned["removed_features_count"] == 3
    assert set(res_pruned["removed_terms"]) == {"alpha", "always", "beta"}

    # Verify in-place state mutation of session.feature_matrix and session.feature_names
    assert session.feature_matrix.shape[1] == 2
    assert set(session.feature_names) == {"delta", "gamma"}
