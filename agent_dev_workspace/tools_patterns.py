import os
import tempfile
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

def make_tools(session):
    """
    Factory function returning pattern mining tools bound to the given session state.
    """

    @tool
    def mine_patterns_tool(
        category_name: str,
        filtering_method: str = "tfidf",
        algorithm: str = "fpgrowth",
        min_sup: Optional[int] = 1,
        k: Optional[int] = 10
    ) -> Dict[str, Any]:
        """
        Mines frequent itemset patterns for a specific category using PAMI pattern mining algorithms.

        Args:
            category_name (str): Name of the category to mine.
            filtering_method (str): Filtering method: 'variance', 'term_frequency', or 'tfidf'. Defaults to 'tfidf'.
            algorithm (str): Mining algorithm: 'fpgrowth', 'topk', or 'maxfpgrowth'. Defaults to 'fpgrowth'.
            min_sup (Optional[int]): Minimum support threshold required for 'fpgrowth' and 'maxfpgrowth'.
            k (Optional[int]): Number of top patterns required for 'topk'.

        Returns:
            dict: Summary containing result_id, category_name, filtering_method, algorithm, and patterns list.
        """
        if session.dataframe is None:
            return {"status": "error", "message": "No dataset loaded in session. Call load_dataset_tool first."}

        df = session.dataframe
        label_col = "category_name" if "category_name" in df.columns else ("label" if "label" in df.columns else None)
        if not label_col:
            return {"status": "error", "message": "No category/label column found in DataFrame."}

        cat_df = df[df[label_col] == category_name]
        if len(cat_df) == 0:
            return {"status": "error", "message": f"No documents found for category '{category_name}'."}

        texts = cat_df["text"].fillna("").astype(str).tolist()

        vectorizer = CountVectorizer(stop_words="english")
        try:
            X_cat = vectorizer.fit_transform(texts)
        except ValueError:
            X_cat = None

        if X_cat is None or X_cat.shape[1] == 0:
            summary = {
                "result_id": session.next_result_id("mine_patterns"),
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "patterns": [],
                "note": "no terms survived filtering"
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        feature_names = np.array(vectorizer.get_feature_names_out())
        X_dense = X_cat.toarray()

        if filtering_method in ["variance", "term_frequency"]:
            if filtering_method == "variance":
                scores = np.var(X_dense, axis=0, ddof=0)
            else:
                scores = np.sum(X_dense, axis=0)

            if len(scores) <= 2:
                surviving_indices = np.array([], dtype=int)
            else:
                p5, p95 = np.percentile(scores, 5), np.percentile(scores, 95)
                surviving_indices = np.where((scores > p5) & (scores < p95))[0]

        elif filtering_method == "tfidf":
            tfidf_transformer = TfidfTransformer()
            tfidf_matrix = tfidf_transformer.fit_transform(X_cat).toarray()
            scores = np.mean(tfidf_matrix, axis=0)
            p20 = np.percentile(scores, 20)
            surviving_indices = np.where(scores >= p20)[0]

        else:
            surviving_indices = np.arange(len(feature_names))

        if len(surviving_indices) == 0:
            summary = {
                "result_id": session.next_result_id("mine_patterns"),
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "patterns": [],
                "note": "no terms survived filtering"
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        kept_terms = feature_names[surviving_indices]
        kept_X = X_dense[:, surviving_indices]

        row_sums = kept_X.sum(axis=1)
        valid_rows = kept_X[row_sums > 0]

        if len(valid_rows) == 0:
            summary = {
                "result_id": session.next_result_id("mine_patterns"),
                "category_name": category_name,
                "filtering_method": filtering_method,
                "algorithm": algorithm,
                "patterns": [],
                "note": "no transactions created"
            }
            session.store_result("mine_patterns_tool", {"category_name": category_name}, summary)
            return summary

        df_trans = pd.DataFrame(valid_rows, columns=kept_terms)

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_file = os.path.join(tmp_dir, "transactional_db.txt")

            from PAMI.extras.convert import DF2DB
            converter = DF2DB.DF2DB(df_trans)
            if hasattr(converter, "createTransactionalDatabase"):
                try:
                    converter.createTransactionalDatabase(db_file, ">=", 1)
                except TypeError:
                    converter.createTransactionalDatabase(db_file)
            else:
                try:
                    converter.convert2TransactionalDatabase(db_file, ">=", 1)
                except TypeError:
                    converter.convert2TransactionalDatabase(db_file)

            patterns_list = []

            if algorithm == "fpgrowth":
                from PAMI.frequentPattern.basic import FPGrowth
                miner = FPGrowth.FPGrowth(db_file, minSup=min_sup if min_sup is not None else 1)
                miner.mine()
                df_pami = miner.getPatternsAsDataFrame()
                if df_pami is not None and not df_pami.empty:
                    for _, row in df_pami.iterrows():
                        pat = str(row["Patterns"]).strip().split("\t")
                        sup = int(row["Support"])
                        patterns_list.append({"pattern": pat, "support": sup})

            elif algorithm == "topk":
                from PAMI.frequentPattern.topk import FAE
                miner = FAE.FAE(db_file, k=k if k is not None else 10)
                miner.mine()
                df_pami = miner.getPatternsAsDataFrame()
                if df_pami is not None and not df_pami.empty:
                    for _, row in df_pami.iterrows():
                        pat = str(row["Patterns"]).strip().split("\t")
                        sup = int(row["Support"])
                        patterns_list.append({"pattern": pat, "support": sup})

            elif algorithm == "maxfpgrowth":
                from PAMI.frequentPattern.maximal import MaxFPGrowth
                miner = MaxFPGrowth.MaxFPGrowth(db_file, minSup=min_sup if min_sup is not None else 1)
                miner.mine()
                df_pami = miner.getPatternsAsDataFrame()
                if df_pami is not None and not df_pami.empty:
                    for _, row in df_pami.iterrows():
                        pat = str(row["Patterns"]).strip().split("\t")
                        sup = int(row["Support"])
                        patterns_list.append({"pattern": pat, "support": sup})

        artifact_key = f"patterns_{category_name}_{filtering_method}_{algorithm}"
        session.artifacts[artifact_key] = patterns_list

        summary = {
            "result_id": session.next_result_id("mine_patterns"),
            "category_name": category_name,
            "filtering_method": filtering_method,
            "algorithm": algorithm,
            "patterns_found": len(patterns_list),
            "patterns": patterns_list
        }

        session.store_result("mine_patterns_tool", {"category_name": category_name, "algorithm": algorithm}, summary)
        return summary

    return [mine_patterns_tool]
