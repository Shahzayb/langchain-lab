# Experiments

## 1. A chat that switches models

Build a terminal chat that prints replies as they arrive. Halfway through, switch from one provider to another and carry on with the same history. Then paste in a real job post and get back an object with title, company, salary and skills. Paste in a recipe and make it fail clearly.

**Use (LangChain):**

## 2. An agent that knows a git repo

Build an agent that answers questions like "who last changed this file, and why?". Write the tool-calling loop yourself, then do the same with `create_agent`. Compare the two and find out where the time and money go.

**Use (LangChain, LangSmith tracing):**

## 3. The repo agent as a graph

Rebuild 2 so that easy questions take a quick path with one model call, and hard ones take a deep path that uses the tools. Watch both paths run.

**Use (LangGraph, LangGraph Studio):**

## 4. Search over the LangChain docs

Load about 50 pages of the LangChain docs into Postgres and search them by meaning. Do it in plain SQL first, then with LangChain's vector store. Explain any difference in the results.

**Use (Postgres, pgvector, LangChain):**

## 5. Prove which search is better

Write 20 questions about the docs and note which page answers each one. Make a second version of your search from 4, for example with a different chunk size, and prove which version finds the right page more often.

**Use (LangSmith Evaluation):**

## 6. A docs agent that tries again

Build an agent that answers from your search in 4. If the results are poor, it rewrites the question and searches again. If the docs can't answer, it says so instead of looping forever or making something up.

**Use (LangGraph):**

## 7. A model that marks the answers

Build an evaluator that decides whether each answer from 6 is correct and backed by the docs. Plant 5 wrong answers and make sure it catches all of them without failing the good ones.

**Use (LangSmith Evaluation, LangChain):**

## 8. Read five pages at once

Give it 5 web pages. It reads them in parallel and merges the findings into one summary. First make the branches clash or lose each other's results, then fix it.

**Use (LangGraph, LangGraph Studio):**

## 9. A chat that remembers you

Build a chat that continues after you kill and restart it. It should also know facts about you in a brand-new conversation. Then use SQL to find out exactly what it saved.

**Use (LangGraph, Postgres):**

## 10. Ask before renaming

Build an agent that suggests better names for files in a copied folder, and renames them only after you approve. Approve after restarting the program, and make sure no file is renamed twice. Do it as a graph, then with `create_agent`.

**Use (LangGraph, LangChain, Postgres):**

## 11. Go back and fix a bad run

Find a run from 6 that went wrong. Go back to the step that failed, change the state there and see if the rest comes out right. Then fix the cause, and add the run to your dataset so it can't come back unnoticed.

**Use (LangSmith tracing and Evaluation, LangGraph Studio):**

## 12. Your LangChain docs helper

Build a helper you'd use while coding. It answers questions about LangChain from the docs, tries again when the results are poor, remembers what you're working on and survives a restart. Only accept a change to it if your evaluation still passes.

**Use (everything):**
