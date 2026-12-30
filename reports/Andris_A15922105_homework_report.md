#Report

*Upon loading the dataset, I inspected it for duplicate rows (found some) and missing text (found none). Looked at some statistics on items per sentiment class (`-1.0` negative, `0.0` neutral, `1.0` positive) and found that texts of a neutral tone were underrepresented. Since the dataset was relatively small, I decided not do apply any subsampling. As shown in `describe_data_6`, all three categories have similar median text lengths (under ~200 characters, which is typical of Reddit comments), with right-skewed outliers extending up to around 2000–2700 characters.

Next up, I tokenized the text data and built the document-term matrix, which I used to look at term frequency across all documents. I also built a heatmap (Andris_homework_plot_dtm_heatmap_23). It obviously required filtering: I first filtered by variance (`variance_filter_19`) with a threshold of 0.05 (didn't want to lose too much data) and then by Spearman correlation (better suited to text data) across all 3 categories. I then visualized the co-correlation of the surviving features (Andris_homework_plot_feature_correlation_24*). Both `variance_filter_19` and `feature_correlation_24` show that raw variance is dominated by high-frequency English stopwords (`the`, `to`, `and`, `of`, etc.), with `trump` appearing near the tail of the top 30 terms by variance.

![DTM Slice (20 docs x 20 terms)](../plots/Andris_homework_plot_dtm_heatmap_23.png)

![Top Terms by Variance (variance_filter_19)](../plots/Andris_homework_plot_turn70.png)

![Feature Correlation Matrix (Top 20 by Variance)](../plots/Andris_homework_plot_feature_correlation_24.png)

I also projected the DTM into 2D using PCA (`reduce_dimensions_28`). All three sentiment classes overlap heavily in a single dense cluster near `Dim 1 ∈ [0, 10]` and `Dim 2 ∈ [-5, 5]`, with a few negative and neutral outliers near `Dim 1 ≈ 40`. This shows that linear PCA on the DTM does not cleanly separate sentiment polarity.

![2D PCA Projection](../plots/Andris_homework_plot_reduce_dimensions_28.png)

Having preprocessed the data, I started mining it: I mined all 3 categories with the same tool and the same settings: filtered by tfidf (so as to filter out stopwords, which showed up repeatedly in the previous visualizations, eg. the aforementioned feature correlation heatmap and the bar chart 'Andris_homework_plot_turn70') and used the topk (k=20) method.

Findings include the fact that Redditors tend to be bearish on the economy and Trump's role therein. The term "economy" also appears in posts/comments categorized as positive, but less rarely and isn't accompanied by other economy-related words (eg. "tariff"). Interestingly enough, neutral and negative texts have a huge overlap in their most frequent terms.

Something that I should mention is that I reloaded the session and had to redo some of my steps, as a consequence of having found an error in the filtering tool, fixing it and reloading the conversation.*



**
