import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

def make_tools(session):
    """
    Factory function returning reduction tools bound to the given session state.
    """

    @tool
    def reduce_dimensions_tool(
        method: str = "pca",
        n_components: int = 2,
        random_state: int = 42,
        perplexity: float = 2.0,
        n_neighbors: int = 3
    ) -> Dict[str, Any]:
        """
        Reduces feature matrix dimensionality using PCA, t-SNE, or UMAP, and creates a scatter plot colored by category.

        Args:
            method (str): Reduction method: 'pca', 'tsne', or 'umap'. Defaults to 'pca'.
            n_components (int): Number of target dimensions (typically 2 for plotting). Defaults to 2.
            random_state (int): Seed for reproducible reduction. Defaults to 42.
            perplexity (float): Perplexity parameter for t-SNE (adjusted for small samples). Defaults to 2.0.
            n_neighbors (int): Number of neighbors parameter for UMAP (adjusted for small samples). Defaults to 3.

        Returns:
            dict: Summary containing result_id, method, coordinates, and explained_variance_ratio (if PCA).
        """
        if session.feature_matrix is None:
            return {"status": "error", "message": "Document-Term Matrix not built. Call build_dtm_tool first."}

        X = session.feature_matrix.toarray()
        n_samples, n_features = X.shape
        method_lower = method.lower()

        explained_variance_ratio = None

        if method_lower == "pca":
            pca = PCA(n_components=n_components, random_state=random_state)
            coords = pca.fit_transform(X)
            explained_variance_ratio = [round(float(v), 4) for v in pca.explained_variance_ratio_]

        elif method_lower == "tsne":
            perp = min(perplexity, max(1.0, float(n_samples - 1)))
            tsne = TSNE(n_components=n_components, perplexity=perp, random_state=random_state, max_iter=250)
            coords = tsne.fit_transform(X)

        elif method_lower == "umap":
            try:
                import umap.umap_ as umap
            except ImportError:
                try:
                    import umap
                except ImportError:
                    return {
                        "status": "error",
                        "message": "UMAP package ('umap-learn') is not installed in this environment."
                    }

            nn = min(n_neighbors, max(2, n_samples - 1))
            reducer = umap.UMAP(n_components=n_components, n_neighbors=nn, random_state=random_state)
            coords = reducer.fit_transform(X)

        else:
            return {"status": "error", "message": f"Unsupported method '{method}'. Choose 'pca', 'tsne', or 'umap'."}

        coords_list = [[round(float(val), 4) for val in row] for row in coords]
        session.artifacts["reduced_coordinates"] = coords_list

        labels = session.labels if session.labels is not None else (
            session.dataframe["category_name"].values if "category_name" in session.dataframe.columns else session.dataframe["label"].values
        )

        df_plot = pd.DataFrame({
            "Dim 1": coords[:, 0],
            "Dim 2": coords[:, 1],
            "Category": labels
        })

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.scatterplot(data=df_plot, x="Dim 1", y="Dim 2", hue="Category", style="Category", s=100, ax=ax)
        ax.set_title(f"2D {method.upper()} Projection")
        fig.tight_layout()

        session.pending_figure = fig

        summary = {
            "result_id": session.next_result_id("reduce_dimensions"),
            "method": method_lower,
            "n_components": n_components,
            "coordinates": coords_list,
            "explained_variance_ratio": explained_variance_ratio
        }

        session.store_result("reduce_dimensions_tool", {"method": method}, summary)
        return summary

    @tool
    def binarize_labels_tool() -> Dict[str, Any]:
        """
        One-hot encodes category labels into binary indicator columns in session.dataframe.

        Returns:
            dict: Summary containing result_id, categories, and binarized_shape.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        df = session.dataframe
        label_col = "category_name" if "category_name" in df.columns else ("label" if "label" in df.columns else None)
        if not label_col:
            return {"status": "error", "message": "No category/label column found in DataFrame."}

        dummies = pd.get_dummies(df[label_col], prefix="cat")
        for col in dummies.columns:
            session.dataframe[col] = dummies[col].astype(int)

        categories = list(dummies.columns)
        session.artifacts["binarized_labels"] = dummies.to_dict(orient="list")

        summary = {
            "result_id": session.next_result_id("binarize_labels"),
            "categories": categories,
            "binarized_shape": list(dummies.shape)
        }

        session.store_result("binarize_labels_tool", {}, summary)
        return summary

    return [reduce_dimensions_tool, binarize_labels_tool]
