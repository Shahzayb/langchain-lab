# Experiments

## 1. A chat that switches models

Build a terminal chat that prints replies as they arrive. Halfway through, switch from one provider to another and carry on with the same history. Then paste in a real job post and get back an object with title, company, salary and skills. Paste in a recipe and make it fail clearly.

**Use (LangChain):**

- `init_chat_model` to load a model from either provider
- `SystemMessage`, `HumanMessage` and `AIMessage` for the history
- `.stream()` for live replies
- `.with_structured_output()` with a Pydantic model for the job post

## 2. An agent that knows a git repo

Build an agent that answers questions like "who last changed this file, and why?". Write the tool-calling loop yourself, then do the same with `create_agent`. Compare the two and find out where the time and money go.

**Use (LangChain, LangSmith tracing):**

- `@tool` to turn functions such as git log, git blame and read file into tools
- `.bind_tools()`, `AIMessage.tool_calls` and `ToolMessage` for your own loop
- `create_agent` for the second version
- `LANGSMITH_TRACING` and `@traceable` to see every model call, tool call and function

## 3. The repo agent as a graph

Rebuild 2 so that easy questions take a quick path with one model call, and hard ones take a deep path that uses the tools. Watch both paths run.

**Use (LangGraph, LangGraph Studio):**

- `StateGraph` with a `TypedDict` for the state
- `.with_structured_output()` to decide between easy and hard
- `add_conditional_edges` to pick the path
- `langgraph.json` and `langgraph dev` to open it in Studio

## 4. Search over the LangChain docs

Load about 50 pages of the LangChain docs into Postgres and search them by meaning. Do it in plain SQL first, then with LangChain's vector store. Explain any difference in the results.

**Use (Postgres, pgvector, LangChain):**

- `RecursiveCharacterTextSplitter` to cut pages into chunks
- `init_embeddings` to turn chunks into vectors
- A `vector` column and the `<=>` operator, through `psycopg`, for the SQL version
- `PGVectorStore` from `langchain-postgres` for the second version

## 5. Prove which search is better

Write 20 questions about the docs and note which page answers each one. Make a second version of your search from 4, for example with a different chunk size, and prove which version finds the right page more often.

**Use (LangSmith Evaluation):**

- `Client.create_dataset` and `Client.create_examples` for the questions
- A plain Python evaluator that checks whether the right page was found
- `Client.evaluate` with `num_repetitions` to run each version
- The comparison view in LangSmith to pick the winner

## 6. A docs agent that tries again

Build an agent that answers from your search in 4. If the results are poor, it rewrites the question and searches again. If the docs can't answer, it says so instead of looping forever or making something up.

**Use (LangGraph):**

- `StateGraph` with separate nodes for search, check, rewrite and answer
- `.with_structured_output()` to judge whether the results are good enough
- `add_conditional_edges` pointing back to an earlier node to make the loop
- An attempt counter in the state, and `END`, to stop it

## 7. A model that marks the answers

Build an evaluator that decides whether each answer from 6 is correct and backed by the docs. Plant 5 wrong answers and make sure it catches all of them without failing the good ones.

**Use (LangSmith Evaluation, LangChain):**

- An evaluator function that calls a model
- `.with_structured_output()` to return a score and a reason
- A dataset with reference answers to mark against
- The evaluator's own traces, to see why it got one wrong

## 8. Read five pages at once

Give it 5 web pages. It reads them in parallel and merges the findings into one summary. First make the branches clash or lose each other's results, then fix it.

**Use (LangGraph, LangGraph Studio):**

- `Send` to start one branch per page
- `Annotated` state keys with a reducer, such as `operator.add`, to merge results
- `RetryPolicy` for pages that fail to load
- Studio to see what each branch wrote to the state

## 9. A chat that remembers you

Build a chat that continues after you kill and restart it. It should also know facts about you in a brand-new conversation. Then use SQL to find out exactly what it saved.

**Use (LangGraph, Postgres):**

- `PostgresSaver` as the checkpointer, for memory inside one conversation
- `thread_id` to tell conversations apart
- `PostgresStore` for facts that carry over between conversations
- `get_state` and `get_state_history` to compare with what you find in the tables

## 10. Ask before renaming

Build an agent that suggests better names for files in a copied folder, and renames them only after you approve. Approve after restarting the program, and make sure no file is renamed twice. Do it as a graph, then with `create_agent`.

**Use (LangGraph, LangChain, Postgres):**

- `interrupt` to pause and `Command(resume=...)` to continue
- `PostgresSaver` so that the pause survives a restart
- `HumanInTheLoopMiddleware` for the `create_agent` version

## 11. Go back and fix a bad run

Find a run from 6 that went wrong. Go back to the step that failed, change the state there and see if the rest comes out right. Then fix the cause, and add the run to your dataset so it can't come back unnoticed.

**Use (LangSmith tracing and Evaluation, LangGraph Studio):**

- Trace filters and feedback scores in LangSmith to find the bad run
- Studio to rerun from an earlier step with changed state
- `get_state_history` and `update_state` to do the same in code
- `Client.create_examples` and `Client.evaluate` to test the fix

## 12. Your LangChain docs helper

Build a helper you'd use while coding. It answers questions about LangChain from the docs, tries again when the results are poor, remembers what you're working on and survives a restart. Only accept a change to it if your evaluation still passes.

**Use (everything):**

- `StateGraph` for the main flow, with `create_agent` as one step inside it
- Your pgvector search from 4 as a tool
- `PostgresSaver` and `PostgresStore` from 9
- LangSmith tracing on every run, and Studio for debugging
- Your dataset from 5 and evaluator from 7 as the pass mark
