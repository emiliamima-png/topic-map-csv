# Topic map from a CSV file (BERTopic)

Upload a CSV, TSV or Excel file of articles (one row per article, with at least a title
column; abstracts and keywords give better topics). The app builds an interactive BERTopic
topic map with trends, topic sizes, a methods paragraph and exports.

Exports from OpenAlex, Scopus, Web of Science, PubMed, Zotero and Covidence are recognised;
you can change the detected columns in the sidebar.

Default settings: all-MiniLM-L6-v2 embeddings, UMAP 15 neighbours, HDBSCAN minimum topic
size 20, outliers reassigned, two-word topic labels, random seed 42.

Files: `app.py` (the app), `requirements.txt` (packages). Deployed on Posit Connect Cloud.
