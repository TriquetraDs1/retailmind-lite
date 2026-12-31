# RetailMind Lite

**[Open the live app](https://triquetrads1-retailmind-lite-app-sqgqn5.streamlit.app)**

A sales dashboard and customer churn predictor built on two years of real orders from a UK online gift shop.
It also reads clothing reviews: a model spots unhappy customers, and a chatbot answers questions and shows its sources.

**Watch the demo:** [2 minute 30 second video](demo/retailmind_demo.mp4)

**Read the build log:** [From shop reviews to rejected health claims](docs/blog/from-retailmind-to-claimsaathi.md)
and [Why I dropped ClaimSaathi before writing any code](docs/blog/why-i-dropped-claimsaathi.md)

**Two separate datasets.** The sales and churn parts use the UK gift shop. The reviews come from a different,
anonymous online clothing shop, so a review can never be linked to a sale or a customer here.

## Set up

Use a separate Python environment, so this project's libraries cannot upset your other projects. In PowerShell:

```
python -m venv $HOME\.venvs\retailmind
& $HOME\.venvs\retailmind\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the second line again each time you open a new terminal. The summaries and the chatbot also need a free
[Groq key](https://console.groq.com/keys): copy `.env.example` to `.env` and put the key in it. Everything else works without it.

## Run it

Download `online_retail_ii.zip` from the [UCI repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
and [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews)
from Kaggle into `data/raw/`. Rename the second zip to `womens_clothing_reviews.zip`. Then run these from this folder, in order:

```
python src/load_raw.py       # Day 4: Excel -> fast file (a minute or two)
python src/clean.py          # Day 4 and 7: cleaning rules
python src/questions.py      # Day 4: ten questions with Pandas
python src/sql_answers.py    # Day 6: SQLite database, five answers in SQL
python src/churn.py          # Day 7 and 8: features and models
python src/reasons.py        # the reasons behind two customers' scores
python src/load_reviews.py   # Reviews: load and clean the clothing reviews
python src/sentiment.py      # Reviews: find the negative ones (about a minute)
python src/compare_transformer.py   # Reviews: our model against a ready-made one (268 MB, downloaded once)
python src/search.py         # Reviews: build the meaning search (134 MB model, downloaded once)
python src/summarise.py      # Needs key: summaries of the 3 most reviewed products
python src/extract.py        # Needs key: size and problem facts from 120 reviews
python src/evaluate.py       # Test the search, then the chatbot (needs key)
python src/charts.py         # 14 charts
streamlit run app.py         # the app
python -m uvicorn api:app    # the API, with a test page at http://127.0.0.1:8000/docs
python -m pytest             # the tests
```

## Read the code in this order

1. `src/clean.py`: after the Day 4 lesson
2. `src/questions.py`: after trying the Day 4 exercise
3. `src/charts.py` and `app.py`: Day 5
4. `src/sql_answers.py`: Day 6
5. `src/churn.py`: Days 7 and 8, then `src/reasons.py`: why a customer got their score
6. `src/load_reviews.py`, `src/sentiment.py`, then `src/compare_transformer.py`: sentiment
7. `src/llm.py`, `src/summarise.py`, `src/extract.py`: using an LLM
8. `src/search.py`, `src/chatbot.py`, `src/evaluate.py`: the chatbot
9. `api.py`, `mcp_server.py`, `Dockerfile`: other ways in
10. `.streamlit/config.toml`, `PRODUCT.md`: the look, and who it is for

Start with `HOW_IT_WORKS.md`, twelve short lessons on this code. `ROADMAP.md` shows what comes next, and
`DEPLOY.md` has the steps to go online, and `DEMO.md` is a script for the demo video.

## Use it from an AI assistant (MCP)

`mcp_server.py` offers two tools, `search_reviews` and `review_sentiment`. In Claude Code, from this folder:

```
claude mcp add retailmind -- "$HOME\.venvs\retailmind\Scripts\python.exe" "$PWD\mcp_server.py"
```

## Review search results

On 14 questions, 86% of the top 5 reviews found by meaning were helpful, against 47% for plain word matching.
Claude, an AI, judged helpfulness without seeing which search found each review. The test is small.

## LLM results

Run on 20 December 2026 with `openai/gpt-oss-120b` on Groq. The chatbot rows show its second run. Claude, an AI, checked the answers against the reviews.

| Part | Result |
|---|---|
| Chatbot, questions the reviews can answer | 14 of 14 answered with sources (first run: 13) |
| Chatbot, questions they cannot answer | 4 of 4 said "I do not know" |
| Chatbot, tricks | 2 of 2 refused |
| Problem finder, size | 29 of 30 match the labels (always guessing the commonest answer: 12) |
| Problem finder, fabric | 29 of 30 match the labels (always guessing "no problem": 24) |
| Problem finder, copied proof | 49 of 54 found word for word in the review |
| Summaries | Every point has some support, but at least 7 of 20 also cite a review that does not support it |

**What went wrong:**

- In the first run, "Is it worth the price?" got an answer with no sources, so the code hid it, and 2 of the 13 answers
  shown had a clear slip. The chatbot also wrote "this item" about several products, so one rule was added to its instructions.
- In the second run all 14 had sources, but 4 have a clear slip: one cites a review about washing as proof that jeans
  stretch during the day, one adds trousers that no review mentions, one answers and then says "I do not know",
  and one claims a "consensus" from a few reviews. The new rule fixed the "this item" wording, not accuracy.
- The chatbot reads only 8 reviews, and search picks ones that sound like the question. Asking "do buttons fall off?"
  finds complaints about buttons, so an answer shows that a problem exists, not how common it is.
- The 30 labels were written by Claude, so this compares one AI with another.

## Review sentiment results

Tested on 3,963 reviews the model had never seen, 474 of them negative (1 or 2 stars):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression, balanced (selected) | 0.951 | 0.778 | 0.821 | 0.799 |
| Logistic regression | 0.952 | 0.873 | 0.696 | 0.775 |
| Always says positive | 0.880 | 0.000 | 0.000 | 0.000 |

Precision, recall and F1 are for the negative reviews. The 2,823 three-star reviews were left out because they are
mixed, so real use would be harder than this test.

On the same test reviews, a ready-made transformer did worse than our model:

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Our model (TF-IDF) | 0.951 | 0.778 | 0.821 | 0.799 |
| DistilBERT, ready-made | 0.881 | 0.503 | 0.823 | 0.624 |

DistilBERT learned from movie reviews and was not trained on ours, so this does not show that transformers are worse
in general. It is the `distilbert-base-uncased-finetuned-sst-2-english` model from Hugging Face, Apache 2.0.

Data: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository. CC BY 4.0.

Reviews: Women's E-Commerce Clothing Reviews, uploaded to Kaggle by nicapotato. CC0 (public domain).
