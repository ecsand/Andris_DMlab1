import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
from langchain_core.tools import tool
from sklearn.feature_extraction.text import CountVectorizer

def make_tools(session):
    """
    Factory function returning DTM tools bound to the given session state.
    """

    @tool
    def build_dtm_tool(
        ngram_range: List[int] = [1, 1],
        min_df: int = 1,
        max_df: float = 1.0
    ) -> Dict[str, Any]:
        """
        Builds a Document-Term Matrix (DTM) from session.dataframe using CountVectorizer.

        Args:
            ngram_range (List[int]): Lower and upper boundary of n-grams as a list [min_n, max_n]. Defaults to [1, 1].
            min_df (int): Minimum document frequency threshold. Defaults to 1.
            max_df (float): Maximum document frequency threshold. Defaults to 1.0.

        Returns:
            dict: Summary containing result_id, n_documents, n_features, feature_names, non_zero, total_elements, and sparsity_pct.
        """
        if session.dataframe is None or "text" not in session.dataframe.columns:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        ngram_tuple = (ngram_range[0], ngram_range[1]) if len(ngram_range) >= 2 else (1, 1)
        texts = session.dataframe["text"].fillna("").astype(str).tolist()

        vectorizer = CountVectorizer(
            ngram_range=ngram_tuple,
            min_df=min_df,
            max_df=max_df
        )

        try:
            X = vectorizer.fit_transform(texts)
        except ValueError as e:
            return {"status": "error", "message": f"Vectorization failed: {str(e)}"}

        feature_names = vectorizer.get_feature_names_out().tolist()

        session.feature_matrix = X
        session.feature_names = feature_names
        session.artifacts["count_vectorizer"] = vectorizer

        if "category_name" in session.dataframe.columns:
            session.set_labels(session.dataframe["category_name"].values)
        elif "label" in session.dataframe.columns:
            session.set_labels(session.dataframe["label"].values)

        n_rows, n_cols = X.shape
        non_zero = int(X.nnz)
        total_elements = n_rows * n_cols
        sparsity_pct = round(100.0 * (1.0 - non_zero / total_elements), 4) if total_elements > 0 else 0.0

        summary = {
            "result_id": session.next_result_id("build_dtm"),
            "n_documents": n_rows,
            "n_features": n_cols,
            "feature_names": feature_names,
            "non_zero": non_zero,
            "total_elements": total_elements,
            "sparsity_pct": sparsity_pct
        }

        session.store_result("build_dtm_tool", {"ngram_range": ngram_range, "min_df": min_df, "max_df": max_df}, summary)
        return summary

    @tool
    def term_frequency_tool() -> Dict[str, Any]:
        """
        Aggregates total term frequencies across all documents in session.feature_matrix.

        Returns:
            dict: Summary containing result_id, total_terms, and term_frequencies dictionary.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        counts = session.feature_matrix.sum(axis=0).A1
        term_frequencies = {
            term: int(count) for term, count in zip(session.feature_names, counts)
        }

        summary = {
            "result_id": session.next_result_id("term_frequency"),
            "total_terms": len(session.feature_names),
            "term_frequencies": term_frequencies
        }

        session.store_result("term_frequency_tool", {}, summary)
        return summary

    @tool
    def dtm_heatmap_tool(n_terms: int = 20, n_documents: int = 20) -> Dict[str, Any]:
        """
        Builds an annotated heatmap plot of a sliced submatrix from session.feature_matrix.

        Args:
            n_terms (int): Number of term columns to include. Defaults to 20.
            n_documents (int): Number of document rows to include. Defaults to 20.

        Returns:
            dict: Summary containing result_id, n_terms, n_documents, terms, and sliced_matrix.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix
        n_docs_actual, n_terms_actual = X.shape

        doc_cutoff = min(n_documents, n_docs_actual)
        term_cutoff = min(n_terms, n_terms_actual)

        sliced_X = X[:doc_cutoff, :term_cutoff].toarray()
        sliced_terms = session.feature_names[:term_cutoff]
        doc_labels = [f"Doc {i}" for i in range(doc_cutoff)]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            sliced_X,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=sliced_terms,
            yticklabels=doc_labels,
            ax=ax
        )
        ax.set_title(f"DTM Slice ({doc_cutoff} docs x {term_cutoff} terms)")
        fig.tight_layout()

        session.pending_figure = fig

        summary = {
            "result_id": session.next_result_id("dtm_heatmap"),
            "n_terms": term_cutoff,
            "n_documents": doc_cutoff,
            "terms": sliced_terms,
            "sliced_matrix": sliced_X.tolist()
        }

        session.store_result("dtm_heatmap_tool", {"n_terms": n_terms, "n_documents": n_documents}, summary)
        return summary

    return [build_dtm_tool, term_frequency_tool, dtm_heatmap_tool]
