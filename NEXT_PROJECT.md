# Next project: Grahak Saathi (a helper for Indian online shoppers)

*Grahak saathi* means "customer's companion". **You write the code. Claude guides you, gives hints and checks your work.**

## The idea

A shopper writes: "My phone arrived broken and the seller refuses a refund. What can I do?"

The app finds the right rule, answers with its source, remembers the conversation and drafts a complaint.
A person must press **Approve** before anything counts as sent. The first version never sends a real email.

## Capstones it covers

| Capstone | Where it appears |
|---|---|
| AIML 3: Document question answering | Answers from Indian consumer rules, with sources |
| AIML 5: Chatbot with memory | Follow-up questions such as "and if they still refuse?" |
| Agentic 1: Knowledge assistant | Upload an order or policy as a PDF (text only) |
| Agentic 2: Team of agents | One finds the rules, one drafts, one checks the draft |
| Agentic 3: Workflow automation | Sort the problem, draft, wait for approval, track it |
| Agentic 4: Monitoring | Record time, cost, errors and wrong answers |

**Left out on purpose**

- AIML 1, predictive dashboard: RetailMind already does this.
- AIML 2 and Agentic 5, recommendations: need the buying history of many real customers.
- AIML 4 and AIML 6, images: a different skill that would double the work.
- AIML 7, forecasting: does not help this shopper.

## Data

| Data | Real? | Check first |
|---|---|---|
| Consumer Protection (E-Commerce) Rules, 2020 | Yes, Indian law | Use the official Gazette text, not a blog |
| Consumer Protection Act, 2019 | Yes, Indian law | Same |
| Return policies of a few Indian shops | Yes | Whether copying is allowed. If not, link to them |
| Flipkart product reviews | Yes, as described by its uploader | The licence, before using or sharing it |
| Example orders and complaints | **No, you write them** | Say "made-up examples" in the app and report |

Never use a real person's order, phone number or complaint.

## Build it in this order

Finish and test one step before starting the next. After step 4 you already have a project you can show.

1. **Search the rules.** Split the documents into numbered rules and find the right ones for a question.
2. **Write 40 test questions first**, including some with no answer and some tricks.
3. **Answer with sources**, and say "I do not know" when the rules do not cover it.
4. **Add memory** and a simple page. Put it online.
5. **Sort the problem** into refund, late delivery, fake product or something else.
6. **Draft a complaint**, with an Approve button.
7. **Split the work between agents** with LangGraph. Keep it only if the test score is better than one agent.
8. **Monitor it**: time, cost, errors and thumbs up or down.

## What must be true at the end

- You can explain every file without help.
- Every answer shows its rule, and every number in the report comes from a test.
- The app says: "This is general information, not legal advice."

## First task, to do yourself

Find the official text of the E-Commerce Rules, 2020. Read the part on the duties of sellers.
Write five questions a shopper might ask, and the rule number that answers each one.
