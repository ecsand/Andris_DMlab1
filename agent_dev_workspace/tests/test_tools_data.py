import numpy as np
import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_data import make_tools

def test_list_files_tool():
    session = SessionState()
    tools = make_tools(session)
    list_files_tool = next(t for t in tools if t.name == "list_files_tool")

    # Test listing a known existing directory (known answer #11)
    result = list_files_tool.invoke({"directory": "newdataset"})

    assert "result_id" in result
    assert result["directory"] == "newdataset"
    assert result["directories"] == []
    assert result["files"] == ["Reddit-stock-sentiment.csv"]
    assert result["total_files"] == 1
    assert result["total_directories"] == 0

def test_list_files_tool_nonexistent():
    session = SessionState()
    tools = make_tools(session)
    list_files_tool = next(t for t in tools if t.name == "list_files_tool")

    result = list_files_tool.invoke({"directory": "non_existent_directory_xyz"})
    assert result["status"] == "error"
    assert "error" in result

def test_tokenize_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    data_tools = make_tools(session)
    tokenize_tool = next(t for t in data_tools if t.name == "tokenize_tool")

    result = tokenize_tool.invoke({})

    # Known answer #10 verification
    expected_tokens_doc0 = ["always", "alpha", "alpha", "alpha", "beta"]
    expected_tokens_doc7 = []

    assert result["total_documents"] == 8
    assert result["total_tokens"] == 27
    assert result["average_tokens_per_doc"] == round(27 / 8, 4)

    assert session.artifacts["tokens"][0] == expected_tokens_doc0
    assert session.artifacts["tokens"][7] == expected_tokens_doc7
    assert session.dataframe["unigrams"].iloc[0] == expected_tokens_doc0
    assert session.dataframe["unigrams"].iloc[7] == expected_tokens_doc7

def test_inspect_data_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    data_tools = make_tools(session)
    inspect_data_tool = next(t for t in data_tools if t.name == "inspect_data_tool")

    head_result = inspect_data_tool.invoke({"n": 3, "position": "head"})
    assert head_result["n_rows_returned"] == 3
    assert head_result["position"] == "head"
    assert head_result["shape"][0] == 8
    assert len(head_result["data"]) == 3
    assert head_result["data"][0]["text"] == "always alpha alpha alpha beta"

    tail_result = inspect_data_tool.invoke({"n": 2, "position": "tail"})
    assert tail_result["n_rows_returned"] == 2
    assert tail_result["position"] == "tail"
    assert len(tail_result["data"]) == 2
    assert tail_result["data"][-1]["text"] == ""

def test_check_missing_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    data_tools = make_tools(session)
    check_missing_tool = next(t for t in data_tools if t.name == "check_missing_tool")

    result = check_missing_tool.invoke({})

    # Known answer #2
    assert result["total_rows"] == 8
    assert result["missing_count"] == 1
    assert result["missing_pct"] == 12.5
    assert result["missing_indices"] == [7]

def test_check_duplicates_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    data_tools = make_tools(session)
    check_duplicates_tool = next(t for t in data_tools if t.name == "check_duplicates_tool")

    # Known answer #3: Check without dropping
    result_check = check_duplicates_tool.invoke({"drop": False})
    assert result_check["total_rows_before"] == 8
    assert result_check["duplicate_count"] == 1
    assert result_check["dropped"] is False
    assert result_check["total_rows_after"] == 8

    # Known answer #3: Drop with keep=False leaves exactly 6 rows (both duplicated rows removed)
    result_drop = check_duplicates_tool.invoke({"drop": True})
    assert result_drop["total_rows_before"] == 8
    assert result_drop["duplicate_count"] == 1
    assert result_drop["dropped"] is True
    assert result_drop["total_rows_after"] == 6
    assert len(session.dataframe) == 6

def test_sample_data_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    data_tools = make_tools(session)
    sample_data_tool = next(t for t in data_tools if t.name == "sample_data_tool")

    # Known answer #13: n=4, random_state=42 selects exact rows [1, 5, 0, 7]
    result = sample_data_tool.invoke({"n": 4, "random_state": 42})

    assert result["total_rows_before"] == 8
    assert result["sampled_rows"] == 4
    assert result["sampled_indices"] == [1, 5, 0, 7]
    assert len(session.dataframe) == 4

def test_describe_data_tool():
    session = SessionState()
    premade_tools, _ = load_workspace_tools("premade_tools", session)
    load_dataset_tool = next(t for t in premade_tools if t.name == "load_dataset_tool")

    load_dataset_tool.invoke({
        "file_path": "agent_dev/sample_fixture.csv",
        "text_column": "text",
        "label_column": "label"
    })

    data_tools = make_tools(session)
    describe_data_tool = next(t for t in data_tools if t.name == "describe_data_tool")

    result = describe_data_tool.invoke({})

    # Known answer #18: overall describe statistics
    overall = result["overall_stats"]
    assert overall["count"] == 8
    assert overall["mean"] == pytest.approx(19.875, abs=1e-3)
    assert overall["std"] == pytest.approx(9.4330, abs=1e-3)
    assert overall["min"] == 0
    assert overall["max"] == 30

    # Known answer #18: per-category stats
    per_cat = result["per_category_stats"]
    assert per_cat["catA"]["count"] == 4
    assert per_cat["catA"]["mean"] == pytest.approx(17.25, abs=1e-3)
    assert per_cat["catA"]["std"] == pytest.approx(12.5, abs=1e-3)

    assert per_cat["catB"]["count"] == 4
    assert per_cat["catB"]["mean"] == pytest.approx(22.5, abs=1e-3)
    assert per_cat["catB"]["std"] == pytest.approx(5.7446, abs=1e-3)

    # Verify that a figure was assigned to session.pending_figure
    assert session.pending_figure is not None
