import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any
from langchain_core.tools import tool
import nltk

# Ensure required NLTK tokenizers are available
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)


def make_tools(session):
    """
    Factory function returning data tools bound to the given session state.
    """

    @tool
    def list_files_tool(directory: str = ".") -> Dict[str, Any]:
        """
        Lists files and subdirectories in the specified directory relative to the workspace.

        Args:
            directory (str): Relative directory path to list. Defaults to current directory (".").

        Returns:
            dict: Summary containing result_id, directory, and list of file/directory names.
        """
        try:
            target_dir = os.path.normpath(directory)
            if not os.path.exists(target_dir):
                return {
                    "error": f"Directory '{directory}' does not exist.",
                    "status": "error"
                }

            entries = sorted(os.listdir(target_dir))
            files = [f for f in entries if os.path.isfile(os.path.join(target_dir, f))]
            directories = [d for d in entries if os.path.isdir(os.path.join(target_dir, d))]

            summary = {
                "result_id": session.next_result_id("list_files"),
                "directory": directory,
                "files": files,
                "directories": directories,
                "total_files": len(files),
                "total_directories": len(directories),
            }

            session.store_result("list_files_tool", {"directory": directory}, summary)
            return summary

        except Exception as e:
            return {"error": str(e), "status": "error"}

    @tool
    def tokenize_tool() -> Dict[str, Any]:
        """
        Tokenizes document text in session.dataframe into lowercased unigrams using NLTK word_tokenize.

        Reads 'text' from session.dataframe, tokenizes each document into lowercased unigram tokens,
        stores the result in session.dataframe['unigrams'] and session.artifacts['tokens'], and stores a result summary.

        Returns:
            dict: Summary containing result_id, total_documents, total_tokens, and average_tokens_per_doc.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        tokens_list: List[List[str]] = []
        total_tokens = 0

        for text in session.dataframe["text"]:
            if text and isinstance(text, str) and text.strip():
                tokens = nltk.word_tokenize(text.lower())
            else:
                tokens = []
            tokens_list.append(tokens)
            total_tokens += len(tokens)

        session.dataframe["unigrams"] = tokens_list
        session.artifacts["tokens"] = tokens_list

        total_docs = len(tokens_list)
        avg_tokens = total_tokens / total_docs if total_docs > 0 else 0.0

        summary = {
            "result_id": session.next_result_id("tokenize"),
            "total_documents": total_docs,
            "total_tokens": total_tokens,
            "average_tokens_per_doc": round(avg_tokens, 4)
        }

        session.store_result("tokenize_tool", {}, summary)
        return summary

    @tool
    def inspect_data_tool(n: int = 5, position: str = "head") -> Dict[str, Any]:
        """
        Inspects a sample of rows from the working DataFrame in session.dataframe.

        Args:
            n (int): Number of rows to return. Defaults to 5.
            position (str): Position from which to sample rows: 'head' or 'tail'. Defaults to 'head'.

        Returns:
            dict: Summary containing result_id, shape, columns, dtypes, and row records.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        df = session.dataframe
        total_rows, total_cols = df.shape

        if position.lower() == "tail":
            sampled_df = df.tail(n)
        else:
            sampled_df = df.head(n)

        records = sampled_df.to_dict(orient="records")
        dtypes_dict = {col: str(dtype) for col, dtype in df.dtypes.items()}

        summary = {
            "result_id": session.next_result_id("inspect_data"),
            "shape": [total_rows, total_cols],
            "columns": list(df.columns),
            "dtypes": dtypes_dict,
            "position": position,
            "n_rows_returned": len(sampled_df),
            "data": records
        }

        session.store_result("inspect_data_tool", {"n": n, "position": position}, summary)
        return summary

    @tool
    def check_missing_tool() -> Dict[str, Any]:
        """
        Checks session.dataframe for missing, null, or empty text values in the 'text' column.

        Returns:
            dict: Summary containing result_id, total_rows, missing_count, missing_pct, and missing_indices.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        df = session.dataframe
        total_rows = len(df)

        missing_indices = []
        for idx, val in enumerate(df["text"]):
            if val is None or pd.isna(val) or (isinstance(val, str) and val.strip() == ""):
                missing_indices.append(idx)

        missing_count = len(missing_indices)
        missing_pct = round((missing_count / total_rows) * 100, 4) if total_rows > 0 else 0.0

        summary = {
            "result_id": session.next_result_id("check_missing"),
            "total_rows": total_rows,
            "missing_count": missing_count,
            "missing_pct": missing_pct,
            "missing_indices": missing_indices
        }

        session.store_result("check_missing_tool", {}, summary)
        return summary

    @tool
    def check_duplicates_tool(drop: bool = False) -> Dict[str, Any]:
        """
        Checks session.dataframe for duplicate rows based on text content, and optionally drops them.

        Args:
            drop (bool): If True, drops duplicate rows in-place using keep=False (removing all copies of duplicates).
                         Defaults to False.

        Returns:
            dict: Summary containing result_id, total_rows_before, duplicate_count, dropped, and total_rows_after.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        df = session.dataframe
        total_rows_before = len(df)

        duplicate_count = int(df.duplicated(subset=["text"], keep="first").sum())

        if drop and duplicate_count > 0:
            session.dataframe.drop_duplicates(subset=["text"], keep=False, inplace=True)
            session.dataframe.reset_index(drop=True, inplace=True)

        total_rows_after = len(session.dataframe)

        summary = {
            "result_id": session.next_result_id("check_duplicates"),
            "total_rows_before": total_rows_before,
            "duplicate_count": duplicate_count,
            "dropped": drop,
            "total_rows_after": total_rows_after
        }

        session.store_result("check_duplicates_tool", {"drop": drop}, summary)
        return summary

    @tool
    def sample_data_tool(n: int = 5, random_state: int = 42) -> Dict[str, Any]:
        """
        Subsamples session.dataframe to n rows for quick exploration or lightweight testing.

        Args:
            n (int): Number of rows to sample. Defaults to 5.
            random_state (int): Random seed for reproducible sampling. Defaults to 42.

        Returns:
            dict: Summary containing result_id, total_rows_before, sampled_rows, sampled_indices, and random_state.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        df = session.dataframe
        total_rows_before = len(df)
        sample_size = min(n, total_rows_before)

        sampled_df = df.sample(n=sample_size, random_state=random_state)
        sampled_indices = [int(idx) for idx in sampled_df.index]

        session.dataframe = sampled_df.reset_index(drop=True)

        summary = {
            "result_id": session.next_result_id("sample_data"),
            "total_rows_before": total_rows_before,
            "sampled_rows": sample_size,
            "sampled_indices": sampled_indices,
            "random_state": random_state
        }

        session.store_result("sample_data_tool", {"n": n, "random_state": random_state}, summary)
        return summary

    @tool
    def describe_data_tool() -> Dict[str, Any]:
        """
        Computes text length summary statistics overall and per category, and builds a box plot.

        Returns:
            dict: Summary containing result_id, overall_stats, and per_category_stats.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        df = session.dataframe.copy()
        df["text_length"] = df["text"].apply(lambda x: len(x) if isinstance(x, str) else 0)

        overall_stats = df["text_length"].describe().to_dict()
        overall_stats = {k: round(v, 4) for k, v in overall_stats.items()}

        per_category_stats = {}
        label_col = "category_name" if "category_name" in df.columns else ("label" if "label" in df.columns else None)
        if label_col:
            for cat_name, group in df.groupby(label_col):
                stats = group["text_length"].describe().to_dict()
                per_category_stats[str(cat_name)] = {k: round(v, 4) for k, v in stats.items()}

        fig, ax = plt.subplots(figsize=(6, 4))
        if label_col and label_col in df.columns:
            df.boxplot(column="text_length", by=label_col, ax=ax)
            ax.set_title("Document Text Length by Category")
            fig.suptitle("")  # Suppress default pandas title
        else:
            df.boxplot(column="text_length", ax=ax)
            ax.set_title("Document Text Length")

        ax.set_ylabel("Text Length (chars)")
        fig.tight_layout()

        session.pending_figure = fig

        summary = {
            "result_id": session.next_result_id("describe_data"),
            "overall_stats": overall_stats,
            "per_category_stats": per_category_stats
        }

        session.store_result("describe_data_tool", {}, summary)
        return summary

    return [
        list_files_tool,
        tokenize_tool,
        inspect_data_tool,
        check_missing_tool,
        check_duplicates_tool,
        sample_data_tool,
        describe_data_tool
    ]
