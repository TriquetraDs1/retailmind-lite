# Designing ClaimSaathi: let code decide, let AI explain

*Part 2 of the ClaimSaathi build log. 1 January 2027. [Read part 1](from-retailmind-to-claimsaathi.md).*

ClaimSaathi will check whether a rejected Indian health insurance claim looks fair. This post covers the proposed design.
**Nothing here has been built or tested yet**, so read it as a plan that may change.

ClaimSaathi is a working name. A separate company, [Claim Saathi](https://claimsaathi.co.in), already offers a similar service,
and this project has no connection with it.

## The answer it gives

A person adds their rejection letter and policy. ClaimSaathi gives one of three answers: **looks fair**,
**looks questionable** or **can't tell**. Each one quotes the rule it rests on and says what to do next.

## The main decision

**AI never decides a date or a limit.**

Many of these questions come down to counting months. India's
[2024 insurance product rules](https://taxguru.in/?p=911146) say, for example:

- The wait for a disclosed pre-existing disease can be at most 36 months of continuous cover.
- After 60 months of continuous cover, an insurer can't contest a claim for non-disclosure, except for established fraud.

A chatbot can get that arithmetic wrong and still sound sure. Ordinary Python code gives the same answer every time, and it
can be tested. So the work is split: AI reads the letter and explains the result, and code applies the rules.

## What happens to a letter

1. **Upload.** The person sees a plain notice, then adds the letter and policy.
2. **Read.** The app extracts the text and hides names and policy numbers. AI fills in a fixed form: dates, reason, clauses.
3. **Confirm.** The person checks those facts, because one wrong date would spoil every later step.
4. **Check.** Python runs each rule: pass, fail or not enough information.
5. **Find.** Search returns the exact wording of the matching rules.
6. **Explain.** AI writes the answer from those results only. Code hides any quote that isn't word for word in its source.
7. **Draft.** If the rejection looks questionable, AI drafts a letter to the insurer.
8. **Approve.** The person edits it, approves it and sends it themselves. The app never contacts anyone.

## Others are working on this too

[Claim Saathi](https://claimsaathi.co.in) and [Policy Check](https://policycheck.online/) already help people with health
policies and rejected claims, and [Bima Nyay](https://github.com/Sarcastic-Soul/bima-nyay) is an open source project in the
same area. They exist today and this is only a design, so I can't claim it is better.

The ideas in this post aren't new either. Other projects already pick the rule by date and keep AI away from the decision.
So the open question is where this project can add something, and that may change who it is for.

## What the research changed

**Rules need dates.** One insurer's published policy wording still shows a 48 month wait and an eight year limit on
challenges. The 2024 rules say 36 and 60 months. Each rule therefore needs a start date to compare with the policy and the claim.

**Real decisions can't be the test data.** The Insurance Ombudsman publishes past decisions, which looked ideal. But they
name the people who complained, and the site's terms forbid copying without permission. The tests will use made-up cases.

**The first cloud plan was dropped.** It used AWS. I wanted free tools, so the design now uses these:

| Job | Tool | Free limit |
|---|---|---|
| AI | Groq | [100 requests a day per model](https://console.groq.com/docs/rate-limits) |
| Hosting | Azure Container Apps | [About 50 hours a month](https://learn.microsoft.com/en-us/azure/container-apps/billing) with one processor |
| Saved cases | Azure Cosmos DB | [25 GB](https://learn.microsoft.com/azure/cosmos-db/free-tier) |
| Rule search | FAISS, reused from RetailMind | Runs inside the app |

**Free has a price.** At four AI calls a case, one Groq model allows about 25 cases a day. Groq also
[stores customer data in the United States](https://console.groq.com/docs/your-data) and may log text for up to 30 days to
investigate errors or abuse, unless that is switched off. Health letters are private, so only made-up ones will be used
until the privacy work and a lawyer's review are done.

## How I'll know if it works

The tests come before the checker: 40 made-up cases, with 15 kept aside until the end. Two mistakes matter most:

- **False hope:** calling a fair rejection questionable.
- **A missed case:** calling a questionable rejection fair.

ClaimSaathi must also beat a plain AI prompt with no rules code. If it can't, the extra parts aren't worth keeping.

## Still open

Some 2026 news articles mention a newer health insurance circular from the regulator, IRDAI. I haven't found an official
copy, so the first job is to check which rules are current. The rules quoted above come from a copy on another website and
also need checking against the official file.

Next come the rules and the 40 test cases, before any checker code.

---

*ClaimSaathi will give general information, not legal advice. The design was researched and drafted with Claude, an AI
assistant. Free limits were checked on 31 December 2026 and can change.*
