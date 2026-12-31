# From shop reviews to rejected health claims

*Part 1 of the ClaimSaathi build log. 1 January 2027.*

My last project could answer "do any clothes shrink?" and show the reviews behind its answer.
My next one starts from a harder question: **my health insurance claim was rejected, does that look fair?**

This post covers what I built in RetailMind Lite, what broke, and what I am taking into ClaimSaathi.
ClaimSaathi is still at the design stage. There is no code to show yet.
It is also a working name: a separate company called [Claim Saathi](https://claimsaathi.co.in) already exists, with no
connection to this project.

## Why rejected claims

Indian health insurers rejected 1.35 crore claims (13.5 million) between FY22 and FY26, about 9 in every 100,
according to [figures given to the Lok Sabha](https://www.deccanchronicle.com/nation/health-insurers-rejected-135-cr-claims-between-fy22-26-2016221).

Some of those rejections will have been correct. But when people take a rejected claim to the Insurance Ombudsman,
the decision often goes their way: 18,809 of 35,186 cases in FY26, or
[about 53%](https://cafemutual.com/news/insurance/38665-fewer-policyholders-are-winning-claim-rejection-cases).
That figure covers all types of insurance, not only health, and only the people who complained.
It does not mean that half of all rejections are wrong. It does mean that a rejection is worth checking.

## What RetailMind Lite does

[RetailMind Lite](https://triquetrads1-retailmind-lite-app-sqgqn5.streamlit.app) has three parts:

- **Sales:** a dashboard on two years of orders from a UK online gift shop. Cleaning took 1,067,371 raw rows down to 997,334.
- **Churn:** a model that estimates which customers may leave, with the reasons behind each score.
- **Reviews:** a model that finds unhappy customers in 22,634 clothing reviews, and a chatbot that answers from the
  reviews and cites them.

I built it with Claude, an AI assistant, which also wrote some of the test labels and checked the chatbot's answers.
Where an AI judged an AI, the [README](../../README.md) says so.

![Bar chart: the longer since a customer's last order, the more likely they are to leave](../../outputs/charts/13_churn_by_recency.png)

## What went wrong

**The data counted sales that never happened.** Some orders were cancelled later, two sheets covered the same nine days,
and postage was listed as if it were a product. Six cleaning rules removed 70,037 rows. Each rule records how many it removed.

**95% accuracy sounded better than it was.** 88% of the test reviews were positive, so a model that always says
"positive" already scores 88%. The more useful number is that the model catches 82% of the negative reviews.

**The bigger model lost.** A ready-made DistilBERT understood "not bad at all", which my simple model gets wrong.
It still scored worse overall, with an F1 of 0.62 against 0.80. It had learned from movie reviews, and it raised 386 false
alarms against 111. Clothing customers often write "size down" in a happy review, and it seemed to read that as a complaint.

**Installing broke on newer Python.** One library was pinned to a file for Python 3.12 only, so newer versions failed.
Each Python version now gets its own file.

**A perfect test score hid mistakes.** This is the one that matters most for ClaimSaathi. In its second test run the
chatbot behaved as planned on all 20 questions: it answered with sources, said "I do not know", or refused a trick.
Then the 14 real answers were read against their sources, and 4 had a clear slip:

- One cited a review about washing as proof that jeans stretch during the day.
- One mentioned trousers that no review mentions.
- One answered the question and then said "I do not know".
- One claimed a "consensus" from a handful of reviews.

The code checked that every cited review existed. It could not check that the review said what the answer claimed.

## What I am taking into ClaimSaathi

A wrong answer about a dress is annoying. A wrong answer about a hospital bill could cost someone money, or stop them
from appealing. So these are the starting rules:

1. **Quote the rule, not just its number.** A reader should see the exact words an answer rests on.
2. **Check the meaning as well as the source.** "The rule exists" and "the rule says this" are separate tests.
3. **Allow "I can't tell".** Some rejections cannot be judged from a letter alone.
4. **Write the test cases first.** They will be made-up claims with expected answers, never a real person's papers.
5. **Keep a person in charge.** ClaimSaathi can draft an appeal. A person decides whether to send it.

It will give general information, not legal advice.

## What comes next

The next step is the design: which official Indian insurance rules apply, how a rejection letter is matched to them, and
which free tools can run it. [Part 2](designing-claimsaathi.md) covers the proposed choices.

---

*RetailMind data: Chen, D. (2012), Online Retail II, UCI Machine Learning Repository, CC BY 4.0. Women's E-Commerce
Clothing Reviews, uploaded to Kaggle by nicapotato, CC0. The insurance figures come from news reports of parliamentary
replies. I have not yet checked them against the original replies.*
