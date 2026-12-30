import sys
import time
from typing import Literal, TypedDict

from langchain.chat_models import init_chat_model
from langgraph.cache.memory import InMemoryCache
from langgraph.config import get_stream_writer
from langgraph.func import entrypoint, task
from langgraph.graph import START, StateGraph
from langgraph.types import CachePolicy, RetryPolicy

MODEL = init_chat_model(
    "openrouter:nvidia/nemotron-3.5-lightning:free", reasoning={"effort": "none"}
)

ME = "a Python developer with 3 years of experience who only works remotely"
POSTS = {
    "acme": "Acme wants a remote Python developer to build APIs. 2+ years needed.",
    "globex": "Globex wants an on-site Java architect in Berlin. 10+ years needed.",
}
failed = set()


def get_post(company):
    log = get_stream_writer()
    log(f"opening the {company} page")
    if company not in failed:
        failed.add(company)
        log("the page timed out")
        raise ConnectionError("the page timed out")
    failed.remove(company)
    return POSTS[company]


def is_fit(post):
    reply = MODEL.invoke(f"I am {ME}. Does this job fit me? Only say yes or no. {post}")
    return reply.text.strip().lower().startswith("yes")


def write_letter(post):
    return MODEL.invoke(f"I am {ME}. Write a 50-word cover letter for: {post}").text


def cut_letter(letter):
    return MODEL.invoke(f"Cut this to one sentence. Reply with it only: {letter}").text


class State(TypedDict):
    company: str
    post: str
    fits: bool
    letter: str


def fetch(state: State):
    return {"post": get_post(state["company"])}


def check(state: State):
    return {"fits": is_fit(state["post"])}


def draft(state: State):
    return {"letter": write_letter(state["post"])}


def shorten(state: State):
    return {"letter": cut_letter(state["letter"])}


def skip(state: State):
    return {"letter": "not a fit"}


def route(state: State) -> Literal["write", "skip"]:
    return "write" if state["fits"] else "skip"


write = (
    StateGraph(State)
    .add_node(draft)
    .add_node(shorten)
    .add_edge(START, "draft")
    .add_edge("draft", "shorten")
    .compile()
)

triage = (
    StateGraph(State)
    .add_node(fetch, retry_policy=RetryPolicy(max_attempts=3))
    .add_node(check, cache_policy=CachePolicy())
    .add_node("write", write)
    .add_node(skip)
    .add_edge(START, "fetch")
    .add_edge("fetch", "check")
    .add_conditional_edges("check", route)
    .compile(cache=InMemoryCache(), name="triage")
)


fetch_task = task(get_post, retry_policy=RetryPolicy(max_attempts=3))
check_task = task(is_fit, cache_policy=CachePolicy())
draft_task = task(write_letter)
shorten_task = task(cut_letter)


@entrypoint(cache=InMemoryCache())
def plain(company: str) -> str:
    post = fetch_task(company).result()
    if not check_task(post).result():
        return "not a fit"
    letter = draft_task(post).result()
    return shorten_task(letter).result()


def watch(flow, start, *modes):
    began = time.perf_counter()
    for chunk in flow.stream(
        start, stream_mode=modes or ["updates", "custom"], subgraphs=True, version="v2"
    ):
        data = chunk["data"]
        if chunk["type"] == "messages":
            print(data[0].text, end="|", flush=True)
            continue
        graph = "/".join(name.split(":")[0] for name in chunk["ns"]) or "main"
        print(f"  {chunk['type']} from {graph}: {str(data)[:250]}")
    print(f"  took {time.perf_counter() - began:.1f}s")


def branch():
    watch(triage, {"company": "acme"})
    watch(triage, {"company": "globex"})


def reuse():
    watch(triage, {"company": "globex"})
    watch(triage, {"company": "globex"})


def compare():
    print("GRAPH")
    watch(triage, {"company": "acme"})
    print("PLAIN")
    watch(plain, "acme")


PARTS = {
    "branch": branch,
    "reuse": reuse,
    "watch": lambda mode="values": watch(triage, {"company": "acme"}, mode),
    "compare": compare,
}

if __name__ == "__main__":
    part, *args = sys.argv[1:] or ["branch"]
    PARTS[part](*args)
