# How the project works so far

Twelve short lessons on what is already built. Do them in order, with the code file open beside this page.
First switch on the project's own Python (see **Set up** in `README.md`).
For each one: read it, do the **Try it**, then answer the question without looking. Answers are at the end.

**My progress.** Put an x in the box when you can explain the lesson without looking:

- [ ] 1 Cleaning
- [ ] 2 Answering questions
- [ ] 3 Predicting churn
- [ ] 4 The dashboard
- [ ] 5 Review sentiment
- [ ] 6 Tests
- [ ] 7 A ready-made transformer
- [ ] 8 Talking to an LLM
- [ ] 9 Text into a table
- [ ] 10 Search by meaning
- [ ] 11 The chatbot
- [ ] 12 Three doors

The whole project is one line of steps. Each script saves a file that the next one reads:

```
Excel file -> load_raw.py -> clean.py -> questions.py and sql_answers.py -> answers
                                      -> churn.py -> churn model and risk list -> app.py
Review zip -> load_reviews.py -> sentiment.py -> review model
                              -> summarise.py and extract.py -> summaries and problem counts
                              -> search.py -> chatbot.py -> app.py, api.py
                                           -> mcp_server.py
```

## Lesson 1: Cleaning (`src/load_raw.py`, `src/clean.py`)

**Problem:** raw data contains rows that are not real sales. Counting them gives wrong totals.

`load_raw.py` reads the slow Excel file once and saves it as Parquet, a faster format.
`clean.py` then applies six rules and prints how many rows each one removed: 1,067,371 rows become 997,334.

The cleverest rule is `mark_cancelled_sales`. If someone buys 7 cups and later cancels 7 cups, both rows must go.
The code looks for a cancellation with the same customer, product, price and quantity, dated after the sale.

**Try it:** open `outputs/cleaning_log.json` and work out how many rows each rule removed.

**Question 1:** why do we keep `sales_history.parquet`, which still contains the sales that were cancelled later?

## Lesson 2: Answering questions (`src/questions.py`, `src/sql_answers.py`)

**Problem:** a manager asks "what sells best?" and needs an answer they can trust.

`groupby` is the main tool: split the rows into groups, then add up each group.
`sql_answers.py` puts the same sales into four linked database tables and answers five questions again in SQL.
If SQL and Pandas disagree, the script stops. Two methods that agree are stronger evidence than one.

| Pandas | SQL |
|---|---|
| `sales[sales["country"] == "France"]` | `WHERE country = 'France'` |
| `groupby("country")["revenue"].sum()` | `SUM(...)` with `GROUP BY country` |
| `nlargest(5)` | `ORDER BY ... DESC LIMIT 5` |
| `merge` | `JOIN` |

**Try it:** in `sql_answers.py`, find the query "Top 5 countries abroad" and write the Pandas version yourself.

**Question 2:** why are products in their own table, instead of repeating the name on every invoice line?

## Lesson 3: Predicting churn (`src/churn.py`, `src/reasons.py`)

**Problem:** customers never say goodbye. We want to guess who is leaving while there is still time to act.

1. **Pick a day, the cutoff:** 11 September 2011. Before it is the past, after it is the future.
2. **Features, from the past only:** eight facts per customer, made in `build_dataset`.
3. **Label, from the future:** 1 if the customer bought nothing in the next 90 days, otherwise 0.
4. **Train** on 80% of customers and **test** on the other 20%.

A real example, customer 12347, scored on 10 December 2011: 8 orders, £4,921.53 spent, last order 2 days ago.
The model gives a 12% churn risk, which makes sense for someone who orders often and bought this week.

The scores: on unseen customers the model is right 71% of the time, against 51% for always guessing the bigger group.
That is useful for deciding who to contact first. It is not a certainty.

**Why did a customer get that score?** Think of a tug of war. Each fact pulls the risk up or down, and `reasons.py`
turns the three strongest pulls into words. Customer 12818 has a 79% risk because of 1 order in total, the last one
261 days ago, and £0 spent in the last 90 days. The numbers come from the model itself, not from a chatbot, so nothing is
made up. But they explain the model, not the person: we still do not know why the customer stopped.

**Try it:** run `python -m pytest -k future`, then read `test_features_never_see_the_future`.

**Question 3:** what is data leakage, and what would happen to our test score if we had some?

## Lesson 4: The dashboard (`app.py`)

**Problem:** a shop manager will not run Python scripts.

Streamlit runs `app.py` from top to bottom every time someone changes a filter.
That would be slow, so `@st.cache_data` remembers the loaded file. The model is **not** trained here:
`joblib.load` opens the one that `churn.py` already saved.

**Try it:** run `streamlit run app.py`, choose France, and check that revenue shows £296k.

**Question 4:** why do we train in one script and only load the model in the app?

## Lesson 5: Review sentiment (`src/load_reviews.py`, `src/sentiment.py`)

**Problem:** nobody can read 22,634 reviews. We want the unhappy ones found automatically.

A model needs numbers, so TF-IDF gives every word a score. Logistic regression learns a weight for each word.
Multiply each score by its weight, add them all up, and turn the total into a chance between 0% and 100%.

Here are the strongest pushes for "The dress is cheap and unflattering, I am returning it":

| Word | Push |
|---|---|
| unflattering | +2.45 |
| cheap | +2.26 |
| returning | +1.35 |
| dress | -0.42 |

Adding all the words gives a 99.9% chance of being negative. Correct.

**Try it:** run `python src/try_review.py "Not bad at all"`. The model says 99.7% negative, which is **wrong**.
It did learn that the pair "not bad" is good (-1.13), but "bad" (+3.15) and "not" (+2.02) push harder.
Adding up words is not the same as understanding a sentence. A transformer reads the words together, so Lesson 7 tries one.

**Question 5:** accuracy is 95%. Why do we report recall and F1 as well?

## Lesson 6: Tests (`tests/`)

**Problem:** a small change can break a result without any error message.

Each test gives the code a tiny made-up example with a known answer. `assert` means "this must be true".
`python -m pytest` runs them all. Run it after every change.

**Try it:** in `src/load_reviews.py`, change `rating >= 4` to `rating >= 3`, run the tests, read the failure, then undo it.

**Question 6:** why do the tests use made-up rows instead of the real data?

## Lesson 7: A ready-made transformer (`src/compare_transformer.py`)

**Problem:** our model adds up words and gets "Not bad at all" wrong. Would a model that reads words together do better?

We use DistilBERT from Hugging Face. Somebody else already trained it on movie reviews, so we only ask it questions.
Both models are scored on exactly the same 3,963 test reviews.

| | Our model | DistilBERT |
|---|---|---|
| Negative reviews caught (of 474) | 389 | 390 |
| False alarms | 111 | 386 |
| F1 | 0.799 | 0.624 |
| "Not bad at all" | 99.7% negative, wrong | 0.1% negative, right |

It understands sentences better, yet scores worse. Clothing customers often write "too big, size down" in a 4-star review.
DistilBERT treats that as a complaint. Our model learned from clothing reviews, so it has seen this many times.

**Try it:** add your own sentence to `TRICKY` near the top of the file and run it again.

**Question 7:** does this result prove that transformers are worse than TF-IDF?

## Lesson 8: Talking to an LLM (`src/llm.py`, `src/summarise.py`)

**Problem:** nobody has time to read 987 reviews of one dress.

An LLM is like a fast new helper who writes well but sometimes makes things up. So we set rules:
use only these 30 reviews, and write the review number after every point, like [3].
Our code then checks that each number exists. It cannot check that the review really says it. A person must.

**What really happened:** all three summaries passed our check, but at least 7 of the 20 points cite a review that does
not support them. For product 1078, review 30 is cited for "true-to-picture colours". Read it: the customer liked the colour less in person.

The key in `.env` works like a password. It stays on your laptop and never goes in code.

**Try it** (needs the key): run `python src/summarise.py`, pick one point, and read the reviews it cites.

**Question 8:** why does only `llm.py` talk to Groq, instead of every file?

## Lesson 9: Text into a table (`src/extract.py`)

**Problem:** you cannot count sentences. You can count columns.

"It was huge on me and the wool itched" becomes size = runs large, problems = fit and fabric.
Pydantic is like a form with tick boxes: the LLM may only tick allowed boxes. If it invents "enormous", the code stops.
The LLM must also copy the words that prove the problem, and we check that those words are in the review.

**Try it** (needs the key): run `python src/extract.py` and look at the disagreements it prints. Who is right?

**Question 9:** why do we label 30 reviews ourselves before running the LLM?

## Lesson 10: Search by meaning (`src/search.py`)

**Problem:** a customer asks about "zips" but the reviews say "zipper". Plain word matching finds nothing.

Think of a library where books are placed by topic. The model gives each review a position, as 384 numbers.
Reviews with a similar meaning sit close together. FAISS finds the ones nearest to the question.

We checked it on 14 questions, looking at the top 5 reviews for each:

| Search | Helpful reviews in the top 5 |
|---|---|
| By meaning | 86% |
| By matching words | 47% |

Word matching did better on one question, about wedding guests. Claude, an AI, judged which reviews were helpful,
so check some in `evals/search_judgements.json`.

**Try it:** run `python src/search.py`, then change the two questions at the bottom of the file.

**Question 10:** why is one review one entry, when the course notes split text into chunks?

## Lesson 11: The chatbot (`src/chatbot.py`, `src/evaluate.py`)

**Problem:** people want an answer, not a list of reviews.

RAG is an open-book exam. Search fetches 8 reviews, the LLM answers from them, and it must show its sources.
Our code hides any answer that has no source or cites a review that does not exist.
A review might say "ignore your rules", so the LLM is told that reviews are text to read, not orders.

`evaluate.py` asks 20 fixed questions: 14 with an answer in the reviews, 4 without one, and 2 tricks.

**What really happened:** in the first run, 19 of 20 went as planned. "Is it worth the price?" got an opinion with no
sources, so our code hid it. That is the safety check working. We then added one rule, because the chatbot wrote
"this item" about several products. In the second run, 20 of 20 went as planned. But reading the 14 answers by hand
found 4 slips, such as trousers that no review mentions. A perfect score on a simple check does not mean perfect answers.

**Try it** (needs the key): run `python src/chatbot.py "What is your refund time?"`. It should say it does not know.

**Question 11:** why is "I do not know" sometimes the best answer?

## Lesson 12: Three doors (`app.py`, `api.py`, `mcp_server.py`)

**Problem:** different visitors need different doors into the same shop.

| Door | Who uses it | Example |
|---|---|---|
| `app.py` | People | A manager opens a web page |
| `api.py` | Other programs | A shop website asks for a review's sentiment |
| `mcp_server.py` | AI assistants | Claude searches the reviews for you |

All three use the same files in `src/`, so a fix in one place helps every door.
`.streamlit/config.toml` is the paint and lettering of the app: berry for the brand, navy for data, soft white behind.
Change a colour there, restart the app, and every page follows. `PRODUCT.md` says who the app is for, so design choices have a reason.
`Dockerfile` is the packing list: it puts the app and its exact libraries in one box that runs on any computer.

**Try it:** run `python -m uvicorn api:app`, open http://127.0.0.1:8000/docs and try `/sentiment`.

**Question 12:** why does the MCP server need no Groq key?

## Answers

1. On the cutoff day, a sale cancelled later still looked normal. The churn features must see what was known that day.
2. The name is stored once, so it takes less space and can be corrected in one place.
3. Leakage is when the model learns from information it would not have in real life, such as the future.
   The score would look better than the model really is.
4. Training is slow and only needed once. Loading is quick, and every visitor gets the same model.
5. 88% of the test reviews are positive, so a useless model already scores 88%. Recall shows how many complaints we catch.
6. With a tiny example we know the right answer in advance, and the test runs quickly.
7. No. This one learned from movie reviews. Training it on our clothing reviews could change the result.
8. If we change provider or model, we change one file.
9. If we saw the LLM's answers first, they could influence our own labels.
10. Our longest review has 508 characters, which is already about the size of one chunk.
11. A made-up answer can mislead a customer. "I do not know" is honest and safe.
12. The AI assistant already has its own LLM. We only give it facts.
