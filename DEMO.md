# Demo script (about 4 minutes)

A finished 2 minute 30 second video is in [demo/retailmind_demo.mp4](demo/retailmind_demo.mp4). It uses a computer voice.
Use the script below if you want to record your own, or if you are asked to present live.

Open the app and these pages before you start recording. Say it in your own words.

| Time | Show | Say |
|---|---|---|
| 0:00 | Title | "Online shops lose customers silently. My app helps a manager see sales, spot customers who may leave, and learn from reviews." |
| 0:30 | Sales, choose France | "This is two years of real orders from a UK gift shop. I removed cancelled orders, test rows and repeats first." |
| 1:00 | Churn | "The model is right 71% of the time on customers it had never seen, against 51% for guessing. So I use it to decide who to contact first. It also gives the reasons for each score." |
| 1:45 | Reviews | "These reviews come from a different shop, a clothing shop. My model catches 82% of unhappy reviews." |
| 2:10 | Type "Not bad at all" | "It also makes mistakes. It adds up words, so it misreads this sentence." |
| 2:30 | Ask the reviews | "The chatbot finds reviews by meaning, answers from them, and shows its sources." |
| 3:00 | Ask "What is your refund time?" | "When the reviews have no answer, it should say so instead of guessing." |
| 3:20 | API page or Claude using MCP | "Other programs and AI assistants can use the same search." |
| 3:40 | Report | "My biggest lesson was..." (choose a true one) |

Open one source in the chatbot part, so people can see where the answer came from.

## Questions you may be asked

1. **Why not use accuracy for reviews?** 88% are positive, so always saying "positive" already scores 88%.
2. **Why did the transformer lose?** It learned from movie reviews, so it read "size down" as a complaint.
3. **What is data leakage?** Using information the model would not have in real life. Churn features stop at the cutoff date.
4. **How do you stop the chatbot inventing answers?** It sees only the reviews, must cite them, and code checks the numbers.
   It can still misread a review: 4 of 14 answers had a slip when they were checked.
5. **What would you improve?** Test churn on other seasons, and train a transformer on clothing reviews.
