import pytest
from agent_pipeline.session_state import SessionState
from agent_pipeline.workspace_loader import load_workspace_tools
from tools_dtm import make_tools as make_dtm_tools
from tools_exploration import make_tools as make_exploration_tools

def test_cosine_similarity_tool():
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

    exploration_tools = make_exploration_tools(session)
    cosine_similarity_tool = next(t for t in exploration_tools if t.name == "cosine_similarity_tool")

    # Known answer #16: doc 0 vs doc 1
    res01 = cosine_similarity_tool.invoke({"doc1_idx": 0, "doc2_idx": 1})
    assert res01["similarity"] == pytest.approx(0.9847, abs=1e-3)

    # Known answer #16: doc 0 vs doc 3
    res03 = cosine_similarity_tool.invoke({"doc1_idx": 0, "doc2_idx": 3})
    assert res03["similarity"] == pytest.approx(0.0909, abs=1e-3)

    # Known answer #16: doc 3 vs doc 4
    res34 = cosine_similarity_tool.invoke({"doc1_idx": 3, "doc2_idx": 4})
    assert res34["similarity"] == pytest.approx(0.9847, abs=1e-3)

    # Known answer #16: doc 0 vs doc 7 (empty row)
    res07 = cosine_similarity_tool.invoke({"doc1_idx": 0, "doc2_idx": 7})
    assert res07["similarity"] == 0.0

def test_feature_correlation_matrix_tool():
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

    exploration_tools = make_exploration_tools(session)
    feature_correlation_matrix_tool = next(t for t in exploration_tools if t.name == "feature_correlation_matrix_tool")

    # Known answer #19: top terms by variance descending
    result = feature_correlation_matrix_tool.invoke({"top_n": 20})

    assert result["terms"] == ["alpha", "gamma", "delta", "beta", "always"]

    corr_matrix = result["correlation_matrix"]
    # Check diagonal
    for i in range(5):
        assert corr_matrix[i][i] == pytest.approx(1.0000, abs=1e-3)

    # alpha (index 0) vs beta (index 3)
    assert corr_matrix[0][3] == pytest.approx(0.8885, abs=1e-3)

    # gamma (index 1) vs delta (index 2)
    assert corr_matrix[1][2] == pytest.approx(0.8307, abs=1e-3)

    # alpha (index 0) vs gamma (index 1)
    assert corr_matrix[0][1] == pytest.approx(-0.5718, abs=1e-3)

    assert session.pending_figure is not None
