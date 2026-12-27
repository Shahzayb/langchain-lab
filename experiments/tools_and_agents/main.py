import asyncio
import sys
from dataclasses import dataclass

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    SummarizationMiddleware,
    ToolRetryMiddleware,
)
from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langsmith import Client, traceable
from langsmith.utils import get_tracer_project

MODEL = init_chat_model("openrouter:nvidia/nemotron-3.5-lightning:free")
BACKUP = init_chat_model("openrouter:recursive/flint-v1.1:free")
BROKEN = init_chat_model("openrouter:nobody/no-such-model")

PROMPT = "You are a job-hunt assistant. Use the tools, never guess. Answer in one or two sentences."
MAX_CALLS = 8

JOBS = {
    1: ("Python Developer", 70_000),
    2: ("Python Data Engineer", 90_000),
    3: ("Junior Python Developer", 40_000),
}
saved = set()
failed = set()


@dataclass
class Profile:
    min_salary: int


ME = Profile(min_salary=60_000)


@tool
def search_jobs(keyword: str, runtime: ToolRuntime[Profile]) -> str:
    """Search job titles by keyword. Returns job ids and titles."""
    found = [
        f"{id}: {title}"
        for id, (title, salary) in JOBS.items()
        if keyword.lower() in title.lower() and salary >= runtime.context.min_salary
    ]
    return "\n".join(found) or "no jobs found"


@tool
def get_job(job_id: int) -> str:
    """Get a job's title and salary."""
    if job_id not in failed:
        failed.add(job_id)
        raise ConnectionError("job site timed out, try again")
    failed.remove(job_id)
    title, salary = JOBS[job_id]
    return f"{title}, ${salary}"


@tool
def save_job(job_id: int) -> str:
    """Save a job to the user's shortlist."""
    saved.add(job_id)
    return f"saved job {job_id}"


TOOLS = {t.name: t for t in (search_jobs, get_job, save_job)}


def show(step, message):
    for call in getattr(message, "tool_calls", []):
        print(f"  {step}: call {call['name']}({call['args']})")
    if message.text:
        print(f"  {step}: {message.text[:300]}")


@traceable
def by_hand(question):
    model = MODEL.bind_tools(list(TOOLS.values()))
    messages = [SystemMessage(PROMPT), HumanMessage(question)]
    for _ in range(MAX_CALLS):
        reply = model.invoke(messages)
        messages.append(reply)
        show("model", reply)
        if not reply.tool_calls:
            return reply.text
        for call in reply.tool_calls:
            runtime = ToolRuntime(
                state={},
                context=ME,
                config={},
                stream_writer=print,
                tool_call_id=call["id"],
                store=None,
            )
            args = {**call["args"], "runtime": runtime}
            try:
                result = TOOLS[call["name"]].invoke({**call, "args": args})
            except Exception as error:
                result = ToolMessage(f"error: {error}", tool_call_id=call["id"])
            messages.append(result)
            show("tools", result)
    print("  stopped: too many model calls")


def ready_made(question, model=MODEL):
    agent = create_agent(
        model,
        list(TOOLS.values()),
        name="ready_made",
        system_prompt=PROMPT,
        context_schema=Profile,
        middleware=[
            ToolRetryMiddleware(max_retries=2),
            ModelFallbackMiddleware(BACKUP),
            SummarizationMiddleware(
                MODEL, trigger=("messages", 10), keep=("messages", 2)
            ),
            ModelCallLimitMiddleware(run_limit=MAX_CALLS),
        ],
    )
    for chunk in agent.stream(
        {"messages": [HumanMessage(question)]},
        context=ME,
        stream_mode="updates",
        version="v2",
    ):
        for step, update in chunk["data"].items():
            for message in (update or {}).get("messages", []):
                show(step, message)


async def report():
    client = Client()
    project = client.read_project(project_name=get_tracer_project())
    async for trace in client.traces.query(
        project_id=str(project.id),
        selects=["NAME", "LATENCY_SECONDS", "TOTAL_TOKENS", "TOTAL_COST"],
    ):
        run, total = trace.root_run, trace.trace_aggregates
        print(
            f"{run.name}: {run.latency_seconds:.1f}s, "
            f"{total.total_tokens} tokens, cost {total.total_cost}"
        )


def both(question):
    print("BY HAND")
    by_hand(question)
    print("READY-MADE")
    ready_made(question)


PARTS = {
    "ask": lambda: both("Find Python jobs and save the best paid one."),
    "backup": lambda: ready_made("Find Python jobs.", BROKEN),
    "long": lambda: ready_made(
        "Search for python, then developer, then engineer, one search at a time. "
        "Then get each job found, one at a time, and tell me who pays most."
    ),
    "runaway": lambda: both(
        "Search for a Rust job. If there is none, search again with a new keyword. Never stop or answer until you find one."
    ),
    "report": lambda: asyncio.run(report()),
}

if __name__ == "__main__":
    PARTS[sys.argv[1] if len(sys.argv) > 1 else "ask"]()
