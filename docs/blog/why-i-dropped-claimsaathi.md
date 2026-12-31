# Why I dropped ClaimSaathi before writing any code

*Part 2 of the build log. 1 January 2027. [Read part 1](from-retailmind-to-claimsaathi.md).*

ClaimSaathi was going to check whether a rejected Indian health insurance claim looked fair. I had a design, a set of
screens and a plan. Then I looked properly at who else was doing it, and stopped.

## What the design was

A person would add their rejection letter and policy, and get one of three answers: looks fair, looks questionable or
can't tell. The main rule was that **AI never decides a date or a limit**.

Many of these questions come down to counting months. India's [2024 insurance product rules](https://taxguru.in/?p=911146),
for example, cap the wait for a disclosed pre-existing disease at 36 months of continuous cover. A chatbot can get that
arithmetic wrong and still sound sure. So AI would read the letter and explain the result, and ordinary Python code would
apply the rules.

## What the research turned up

**Rules need dates.** One insurer's published policy wording still shows a 48 month wait, although the 2024 rules say 36.
A checker has to know which rule applied when.

**Real decisions couldn't be the test data.** The Insurance Ombudsman publishes past decisions, but they name the people
who complained, and the site's terms forbid copying without permission.

**Free has a price.** The free AI service I planned to use [stores customer data in the United States](https://console.groq.com/docs/your-data)
and may log text for up to 30 days to investigate errors or abuse, unless that is switched off. That matters for health letters.

## Why I stopped

**The market was crowded.** The name was already taken by [a separate company](https://claimsaathi.co.in) with a similar service.
Several other products also help people challenge a rejection.

**My "different" idea wasn't different.** I thought picking the rule by date would set this project apart. An early draft of
this post said so. At least three other projects already do it.

**Trying the rivals taught more than reading about them.** Four products got the same made-up letter, describing a rejection
that looked fair. Three of them encouraged a fight anyway. That was one try each, so it says little about any single product.
But it does show that saying "this rejection looks fair" is harder than it sounds.

## The lesson: test the rivals first

The design and the screens came before the market check, and the market check is what changed
the decision. The order should have been: find the problem, try what already exists, then design.

Stopping here cost some planning. Stopping after building would have cost much more.

---

*The research, design and product tests were done with Claude, an AI assistant. This post is general information, not legal
advice. The rule quoted above comes from a copy on another website, not the official file.*
