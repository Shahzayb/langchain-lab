# Experiments

## 1. A chat on OpenRouter

Build a terminal chat on free OpenRouter models that prints replies as they arrive, shows the model's thinking apart from its answer, and reports tokens, cost and how long the first word took. Switch models halfway through and carry on with the same conversation, and turn the thinking up or down. Then paste in a real job post and get back its title, company, salary and skills, once by having the model fill in a tool and once by making it follow an exact shape, and compare the two. Pull several posts out at once, make a recipe fail clearly, and make a bad key, no credits, rate limits and cut-off replies fail clearly too.

## 2. Tools and agents

Give a model some tools and write the loop that lets it use them yourself, then rebuild it with LangChain's ready-made agent and see what it handles for you. Add retries, a backup model and a way to keep long conversations short. Pass extra information to the tools without the model seeing it, watch the agent's steps live, and see what happens when it runs too long. Use LangSmith to compare both versions on speed, tokens and cost. Decide at kickoff what the agent does and which tools it gets.

## 3. Graphs

Build a flow in LangGraph as steps connected by arrows, with shared state between them and a branch that picks which way to go. Move part of it into its own smaller graph, make some steps retry or reuse earlier results, and try the different ways of watching it run. Open it in LangGraph Studio, then write the same flow in LangGraph's simpler plain-Python style and compare the two. Decide at kickoff what flow to model.

## 4. Vector search

Load documents into Postgres, cut them into chunks, turn the chunks into vectors and search them by meaning in plain SQL. Compare index types, filter by things like source or date, make results less repetitive, and mix meaning search with ordinary keyword search. Then rebuild it with LangChain's Postgres integration and explain any difference in the results. Decide at kickoff what to index.

## 5. Evaluating retrieval

Write a set of test questions with the answers you expect, and use LangSmith to run two or more versions of a search against them. Score each version with your own checks, add overall scores like how often the right result is near the top, run the tests more than once to see how much results vary, and compare the versions side by side on quality, cost and speed. Decide at kickoff what to compare and what "better" means.

## 6. Agents that retry

Build an agent in LangGraph that judges its own results, rewrites the question and tries again when they're poor. Give it a limit so it gives up cleanly, make it say so when it can't answer instead of making something up, have it show where its answer came from, and let the user watch its progress. Decide at kickoff what it answers.

## 7. Model as judge

Use a model to grade answers, both against a known correct answer and without one, and also have it pick the better of two answers and judge the steps an agent took. Check the grader against your own judgement, slip in wrong answers to see what it misses, and run it on live traffic in LangSmith. Decide at kickoff what to grade.

## 8. Parallel branches

Split work into branches in LangGraph that run at the same time and merge back together, first with a fixed number of branches and then with as many as the input needs. Make the branches overwrite or lose each other's results, then fix how they merge. Handle a branch that fails, limit how many run at once, and watch it all in LangGraph Studio. Decide at kickoff what work to split.

## 9. Memory

Make a LangGraph chat remember a conversation in Postgres, kill and restart it, and step back through earlier states. Compare how often it saves and what that costs. Then give it memory that lasts across conversations, organised and searchable by meaning, and decide what's worth saving and when. Finally, look at exactly what was saved with SQL. Decide at kickoff what to remember.

## 10. Human in the loop

Make a LangGraph flow stop and wait for a person's approval, then continue, even after the program restarts. Make sure nothing happens twice when it picks up again. Then rebuild it with LangChain's ready-made agent, where the person can approve, edit or reject each action. Decide at kickoff which action needs approval.

## 11. Debugging runs

Find a run that went wrong in LangSmith, go back to the step where it failed, change what the program knew at that point and run the rest again, both in code and in LangGraph Studio. Fix the real cause, add the run to your tests and rerun them to prove it can't come back unnoticed. Decide at kickoff which run to fix.

## 12. Capstone

Combine everything into a tool you'd actually use: agents, graphs, search, memory, approvals and evaluation. Set limits for cost and speed, reuse repeated prompts to save money, watch how it does on real use, and only accept a change when your tests still pass. Decide at kickoff what to build.
