import numpy as np
import pandas as pd
from typing import List, Dict, Any
from langchain_core.tools import tool
from scipy.stats import spearmanr

def make_tools(session):
    """
    Factory function returning feature filtering tools bound to the given session state.
    """

    @tool
    def variance_filter_tool(threshold: float = 0.15) -> Dict[str, Any]:
        """
        Calculates term variance across documents in session.feature_matrix and flags terms below the variance threshold.

        Args:
            threshold (float): Variance threshold below which features are flagged for removal. Defaults to 0.15.

        Returns:
            dict: Summary containing result_id, threshold, total_features, kept_features_count, removed_features_count, kept_terms, and removed_terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix.toarray()
        feature_names = session.feature_names

        variances = np.var(X, axis=0, ddof=0)

        df_report = pd.DataFrame({
            "term": feature_names,
            "variance": [round(float(v), 6) for v in variances]
        }).sort_values(by="variance", ascending=False).reset_index(drop=True)

        kept_df = df_report[df_report["variance"] >= threshold]
        removed_df = df_report[df_report["variance"] < threshold]

        kept_terms = kept_df["term"].tolist()
        removed_terms = removed_df["term"].tolist()

        summary = {
            "result_id": session.next_result_id("variance_filter"),
            "threshold": threshold,
            "total_features": len(feature_names),
            "kept_features_count": len(kept_terms),
            "removed_features_count": len(removed_terms),
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
            "variances": {row["term"]: float(row["variance"]) for _, row in df_report.iterrows()}
        }

        session.store_result("variance_filter_tool", {"threshold": threshold}, summary, full_report=df_report)
        return summary

    @tool
    def pearson_filter_tool(target_class: str, threshold: float = 0.2) -> Dict[str, Any]:
        """
        Computes Pearson correlation between each feature count and a target class vector,
        and filters session.feature_matrix in place based on an absolute correlation threshold.

        Args:
            target_class (str): Name of the target category to correlate against.
            threshold (float): Minimum absolute correlation threshold (|r| >= threshold) to keep a feature. Defaults to 0.2.

        Returns:
            dict: Summary containing result_id, target_class, threshold, total_features, kept_features_count, removed_features_count, kept_terms, and removed_terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        labels = session.labels if session.labels is not None else (
            session.dataframe["category_name"].values if "category_name" in session.dataframe.columns else session.dataframe["label"].values
        )
        y = (np.array(labels) == target_class).astype(float)

        X = session.feature_matrix.toarray()
        correlations = {}
        kept_indices = []
        kept_terms = []
        removed_terms = []

        for i, term in enumerate(session.feature_names):
            x = X[:, i]
            if np.std(x) == 0 or np.std(y) == 0:
                r = 0.0
            else:
                r = float(np.corrcoef(x, y)[0, 1])
            r_rounded = round(r, 4)
            correlations[term] = r_rounded

            if abs(r_rounded) >= threshold:
                kept_indices.append(i)
                kept_terms.append(term)
            else:
                removed_terms.append(term)

        # Mutate session state in place if any terms survive
        if kept_indices:
            from scipy.sparse import csr_matrix
            session.feature_matrix = csr_matrix(X[:, kept_indices])
            session.feature_names = kept_terms

        df_report = pd.DataFrame({
            "term": list(correlations.keys()),
            "pearson_r": list(correlations.values())
        }).sort_values(by="pearson_r", ascending=False).reset_index(drop=True)

        summary = {
            "result_id": session.next_result_id("pearson_filter"),
            "target_class": target_class,
            "threshold": threshold,
            "total_features": len(correlations),
            "kept_features_count": len(kept_terms),
            "removed_features_count": len(removed_terms),
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
            "correlations": correlations
        }

        session.store_result("pearson_filter_tool", {"target_class": target_class, "threshold": threshold}, summary, full_report=df_report)
        return summary

    @tool
    def spearman_filter_tool(target_class: str, threshold: float = 0.2) -> Dict[str, Any]:
        """
        Computes Spearman rank correlation between each feature count and a target class vector,
        and filters session.feature_matrix in place based on an absolute correlation threshold.

        Args:
            target_class (str): Name of the target category to correlate against.
            threshold (float): Minimum absolute correlation threshold (|r| >= threshold) to keep a feature. Defaults to 0.2.

        Returns:
            dict: Summary containing result_id, target_class, threshold, total_features, kept_features_count, removed_features_count, kept_terms, and removed_terms.
        """
        if session.feature_matrix is None or session.feature_names is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        labels = session.labels if session.labels is not None else (
            session.dataframe["category_name"].values if "category_name" in session.dataframe.columns else session.dataframe["label"].values
        )
        y = (np.array(labels) == target_class).astype(float)

        X = session.feature_matrix.toarray()
        correlations = {}
        kept_indices = []
        kept_terms = []
        removed_terms = []

        for i, term in enumerate(session.feature_names):
            x = X[:, i]
            if np.std(x) == 0 or np.std(y) == 0:
                r = 0.0
            else:
                res = spearmanr(x, y)
                r = float(res.statistic) if hasattr(res, 'statistic') else float(res[0])
            r_rounded = round(r, 4)
            correlations[term] = r_rounded

            if abs(r_rounded) >= threshold:
                kept_indices.append(i)
                kept_terms.append(term)
            else:
                removed_terms.append(term)

        # Mutate session state in place if any terms survive
        if kept_indices:
            from scipy.sparse import csr_matrix
            session.feature_matrix = csr_matrix(X[:, kept_indices])
            session.feature_names = kept_terms

        df_report = pd.DataFrame({
            "term": list(correlations.keys()),
            "spearman_r": list(correlations.values())
        }).sort_values(by="spearman_r", ascending=False).reset_index(drop=True)

        summary = {
            "result_id": session.next_result_id("spearman_filter"),
            "target_class": target_class,
            "threshold": threshold,
            "total_features": len(correlations),
            "kept_features_count": len(kept_terms),
            "removed_features_count": len(removed_terms),
            "kept_terms": kept_terms,
            "removed_terms": removed_terms,
            "correlations": correlations
        }

        session.store_result("spearman_filter_tool", {"target_class": target_class, "threshold": threshold}, summary, full_report=df_report)
        return summary

    return [variance_filter_tool, pearson_filter_tool, spearman_filter_tool]
