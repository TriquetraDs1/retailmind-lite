# Roadmap: what we build next

Written on 20 December 2026. Submission is 15 January 2027.

**How each stage works:** Claude explains the idea, builds it in small pieces, tests it, and shows real results.
Then you explain it back. We start the next stage only after you say yes.

## Part A: Before submission

| Stage | Status | What is left |
|---|---|---|
| Ready-made transformer | Done | |
| Review summaries | Done and checked | Read one yourself |
| Structured extraction | Done and measured | Check the 30 labels yourself |
| Search by meaning | Done and measured | Check some judgements |
| Chatbot and 20-question test | Done and checked | Read the answers yourself |
| Review pages in the app | Done | |
| API | Done and tested | |
| MCP server | Done and tested | Connect it to an AI app |
| Docker (optional) | File written, not tried | Docker Desktop fails to open on this laptop |
| App online | [Live](https://triquetrads1-retailmind-lite-app-sqgqn5.streamlit.app) | |
| Learn all 12 lessons | In progress | Explain each file back |
| Report and demo | Done ([video](demo/retailmind_demo.mp4)) | |
| Submit | Not yet | Submit by 15 January |

## Part B: After submission, one at a time

These can be added here or used in your next project, which you will build yourself with Claude as a guide. Its plan is in `NEXT_PROJECT.md`.

1. **An agent with LangGraph.** It picks the right tool for a question: sales database, churn list or review search.
   This is a real use for an agent, because the steps depend on the question.
2. **Agent evals and tracing with Langfuse.** See every step the agent took, what it cost and where it went wrong.
3. **Automatic tests with GitHub Actions.** Tests and evals run by themselves on every change.
4. **Cloud.** Run the Docker version on AWS or Azure.
5. **PyTorch and LoRA fine-tuning.** Fine-tune a small model on the reviews and test whether it beats our simple one.

Not included: computer vision, because the project has no images. It would be better as a separate project.

## What you need to prepare

- **A Groq key** (done). For the online app, type it into the host's secrets page yourself.
- **A GitHub account** (done). The code is at https://github.com/TriquetraDs1/retailmind-lite
