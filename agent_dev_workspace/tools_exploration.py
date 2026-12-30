import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
from langchain_core.tools import tool
from sklearn.metrics.pairwise import cosine_similarity

def make_tools(session):
    """
    Factory function returning exploration tools bound to the given session state.
    """

    @tool
    def cosine_similarity_tool(doc1_idx: int, doc2_idx: int) -> Dict[str, Any]:
        """
        Calculates the cosine similarity between two documents in session.feature_matrix.

        Args:
            doc1_idx (int): Index of the first document.
            doc2_idx (int): Index of the second document.

        Returns:
            dict: Summary containing result_id, doc1_idx, doc2_idx, and similarity score.
        """
        if session.feature_matrix is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix
        n_docs = X.shape[0]

        if doc1_idx < 0 or doc1_idx >= n_docs or doc2_idx < 0 or doc2_idx >= n_docs:
            return {"status": "error", "message": f"Document index out of bounds. Must be between 0 and {n_docs - 1}."}

        v1 = X[doc1_idx].toarray()
        v2 = X[doc2_idx].toarray()

        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 == 0 or norm2 == 0:
            sim = 0.0
        else:
            sim = float(cosine_similarity(v1, v2)[0, 0])

        summary = {
            "result_id": session.next_result_id("cosine_similarity"),
            "doc1_idx": doc1_idx,
            "doc2_idx": doc2_idx,
            "similarity": round(sim, 4)
        }

        session.store_result("cosine_similarity_tool", {"doc1_idx": doc1_idx, "doc2_idx": doc2_idx}, summary)
        return summary

    @tool
    def feature_correlation_matrix_tool(top_n: int = 20) -> Dict[str, Any]:
        """
        Computes feature-versus-feature Pearson correlation heatmap for top terms by variance.

        Args:
            top_n (int): Number of top variance features to correlate. Defaults to 20.

        Returns:
            dict: Summary containing result_id, terms, and correlation_matrix.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix.toarray()
        feature_names = np.array(session.feature_names)

        variances = np.var(X, axis=0, ddof=0)
        n_features = len(feature_names)
        cutoff = min(top_n, n_features)

        top_indices = np.argsort(-variances)[:cutoff]
        top_terms = feature_names[top_indices].tolist()
        top_X = X[:, top_indices]

        corr_matrix = np.corrcoef(top_X, rowvar=False)
        corr_list = [[round(float(val), 4) for val in row] for row in corr_matrix]

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            xticklabels=top_terms,
            yticklabels=top_terms,
            ax=ax,
            vmin=-1,
            vmax=1
        )
        ax.set_title(f"Feature Correlation Matrix (Top {cutoff} by Variance)")
        fig.tight_layout()

        session.pending_figure = fig

        summary = {
            "result_id": session.next_result_id("feature_correlation"),
            "top_n": cutoff,
            "terms": top_terms,
            "correlation_matrix": corr_list
        }

        session.store_result("feature_correlation_matrix_tool", {"top_n": top_n}, summary)
        return summary

    return [cosine_similarity_tool, feature_correlation_matrix_tool]
