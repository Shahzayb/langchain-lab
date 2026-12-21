import os
import sys
import time

from langchain.chat_models import init_chat_model
from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.exceptions import IncompleteStreamError, ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from openrouter.errors import (
    NotFoundResponseError,
    OpenRouterError,
    PayloadTooLargeResponseError,
    PaymentRequiredResponseError,
    TooManyRequestsResponseError,
    UnauthorizedResponseError,
)

from experiments.openrouter_chat.extract import (
    METHODS,
    Extraction,
    NoStructuredOutputError,
    NotAJobPostError,
    extract,
    extract_many,
)

MODELS = {
    "intellect": "prime-intellect/intellect-4:free",
    "glm": "z-ai/glm-5.3:free",
}

SYSTEM = SystemMessage(
    "You are a helpful assistant in a terminal chat. Keep answers short."
)

HELP = """commands:
  /model [intellect|glm|<openrouter id>]  show or switch the model, history is kept
  /think [<level>|off|default]            show or set reasoning effort
  /job                                    paste one job post, extract it with both methods
  /batch                                  paste several job posts separated by ---, extract in parallel
  /history                                show the message history
  /usage                                  show session tokens and cost
  /reset                                  clear the history
  /quit                                   exit
anything else is sent to the model"""

DIM = "\033[2m"
BOLD = "\033[1m"
RED = "\033[31m"
RESET = "\033[0m"


class Session:
    def __init__(self) -> None:
        self.model_id = MODELS["intellect"]
        self.reasoning: dict | None = None
        self.history: list[BaseMessage] = [SYSTEM]
        self.cost = 0.0
        self.model = self.build()

    def build(self) -> BaseChatModel:
        return init_chat_model(
            self.model_id,
            model_provider="openrouter",
            reasoning=self.reasoning,
            require_finish_signal=True,
            max_retries=2,
        )

    def add_cost(self, message: AIMessage) -> float:
        cost = float(message.response_metadata.get("cost") or 0)
        self.cost += cost
        return cost


def stats(
    message: AIMessage, cost: float, seconds: float, first_token: float | None = None
) -> str:
    usage = message.usage_metadata or {}
    reasoning = (usage.get("output_token_details") or {}).get("reasoning")
    parts = [
        message.response_metadata.get("model_name", "?"),
        f"finish={message.response_metadata.get('finish_reason', '?')}",
        f"in={usage.get('input_tokens', '?')}",
        f"out={usage.get('output_tokens', '?')}",
    ]
    if reasoning:
        parts.append(f"reasoning={reasoning}")
    parts.append(f"${cost:.6f}")
    if first_token is not None:
        parts.append(f"first token {first_token:.2f}s")
    parts.append(f"total {seconds:.2f}s")
    return f"{DIM}[{' | '.join(parts)}]{RESET}"


def read_block(prompt: str) -> str:
    print(f"{prompt} (end with a line containing only END)")
    lines = []
    while (line := input()) != "END":
        lines.append(line)
    return "\n".join(lines).strip()


def chat(session: Session, text: str) -> None:
    session.history.append(HumanMessage(text))
    start = time.perf_counter()
    first_token = None
    full: AIMessageChunk | None = None
    in_reasoning = False
    try:
        for chunk in session.model.stream(session.history):
            full = chunk if full is None else full + chunk
            for block in chunk.content_blocks:
                if block["type"] == "reasoning" and (
                    reasoning := block.get("reasoning")
                ):
                    first_token = first_token or time.perf_counter() - start
                    if not in_reasoning:
                        print(f"{DIM}thinking: ", end="")
                        in_reasoning = True
                    print(reasoning, end="", flush=True)
                elif block["type"] == "text" and block["text"]:
                    first_token = first_token or time.perf_counter() - start
                    if in_reasoning:
                        print(RESET)
                        in_reasoning = False
                    print(block["text"], end="", flush=True)
    except BaseException:
        session.history.pop()
        print(RESET)
        raise
    print(RESET)
    if full is None:
        session.history.pop()
        return
    session.history.append(AIMessage(full.text))
    cost = session.add_cost(full)
    print(stats(full, cost, time.perf_counter() - start, first_token))


def show_extraction(session: Session, extraction: Extraction) -> None:
    cost = session.add_cost(extraction.raw)
    print(f"{BOLD}{extraction.method}{RESET}")
    raw = extraction.raw.tool_calls or extraction.raw.text
    print(f"{DIM}raw: {raw}{RESET}")
    print(extraction.job.model_dump_json(indent=2))
    print(stats(extraction.raw, cost, extraction.seconds))


def job(session: Session) -> None:
    text = read_block("paste a job post")
    if not text:
        return
    for method in METHODS:
        try:
            show_extraction(session, extract(session.model, text, method))
        except NotAJobPostError as error:
            print(f"{RED}{method}: {error}{RESET}")
        except NoStructuredOutputError as error:
            print(f"{RED}{error}{RESET}")


def batch(session: Session) -> None:
    text = read_block("paste job posts separated by a line containing only ---")
    texts = [part.strip() for part in text.split("\n---\n") if part.strip()]
    if not texts:
        return
    print(f"{DIM}extracting {len(texts)} posts in parallel{RESET}")
    for index, result in enumerate(
        extract_many(session.model, texts, "json_schema"), start=1
    ):
        print(f"{BOLD}post {index}{RESET}")
        if isinstance(result, Exception):
            print(f"{RED}{explain(result)}{RESET}")
        else:
            show_extraction(session, result)


def model_command(session: Session, arg: str) -> None:
    if not arg:
        profile = session.model.profile or {}
        print(f"model: {session.model_id}")
        print(f"context: {profile.get('max_input_tokens', '?')} tokens")
        print(f"reasoning levels: {profile.get('reasoning_effort_levels', '?')}")
        print(f"presets: {', '.join(f'{k}={v}' for k, v in MODELS.items())}")
        return
    session.model_id = MODELS.get(arg, arg)
    session.model = session.build()
    print(
        f"{DIM}now using {session.model_id}, {len(session.history)} messages kept{RESET}"
    )


def think_command(session: Session, arg: str) -> None:
    levels = (session.model.profile or {}).get("reasoning_effort_levels") or []
    if not arg:
        print(
            f"reasoning: {session.reasoning or 'model default'}, levels: {levels or '?'}"
        )
        return
    if arg == "default":
        session.reasoning = None
    elif arg == "off":
        session.reasoning = {"effort": "none"}
    elif levels and arg not in levels:
        print(f"{RED}{session.model_id} supports {levels}{RESET}")
        return
    else:
        session.reasoning = {"effort": arg}
    session.model = session.build()
    print(f"{DIM}reasoning: {session.reasoning or 'model default'}{RESET}")


def history_command(session: Session) -> None:
    for message in session.history:
        text = message.text.replace("\n", " ")
        print(f"{DIM}{type(message).__name__:>13}{RESET} {text[:100]}")


def usage_command(session: Session, usage: dict) -> None:
    for model, counts in usage.items():
        print(
            f"{model}: in={counts['input_tokens']} out={counts['output_tokens']} total={counts['total_tokens']}"
        )
    print(f"cost: ${session.cost:.6f}")


def explain(error: Exception) -> str:
    match error:
        case UnauthorizedResponseError():
            return "OpenRouter rejected the API key, check OPENROUTER_API_KEY in .env"
        case PaymentRequiredResponseError():
            return "OpenRouter account is out of credits"
        case TooManyRequestsResponseError():
            return "rate limited by OpenRouter, wait and try again"
        case NotFoundResponseError():
            return "model not found, check the id on openrouter.ai/models"
        case PayloadTooLargeResponseError():
            return "the conversation is too long for this model, try /reset"
        case IncompleteStreamError():
            return "the stream ended without a finish reason, the reply may be cut off"
        case ModelRefusalError():
            return f"the model refused: {error}"
        case NotAJobPostError() | NoStructuredOutputError():
            return str(error)
        case OpenRouterError():
            return f"OpenRouter error {error.status_code}: {error.message}"
        case _:
            return f"{type(error).__name__}: {error}"


def main() -> None:
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit(
            "OPENROUTER_API_KEY is not set. Add it to .env and run with: ./run openrouter_chat"
        )
    session = Session()
    print(f"chatting with {session.model_id}, /help for commands")
    with get_usage_metadata_callback() as usage:
        while True:
            try:
                text = input(f"{BOLD}you>{RESET} ").strip()
            except EOFError, KeyboardInterrupt:
                print()
                break
            if not text:
                continue
            command, _, arg = text.partition(" ")
            arg = arg.strip()
            try:
                match command:
                    case "/quit":
                        break
                    case "/help":
                        print(HELP)
                    case "/model":
                        model_command(session, arg)
                    case "/think":
                        think_command(session, arg)
                    case "/job":
                        job(session)
                    case "/batch":
                        batch(session)
                    case "/history":
                        history_command(session)
                    case "/usage":
                        usage_command(session, usage.usage_metadata)
                    case "/reset":
                        session.history = [SYSTEM]
                    case _ if command.startswith("/"):
                        print(f"unknown command {command}, /help for commands")
                    case _:
                        chat(session, text)
            except KeyboardInterrupt:
                print(f"{DIM}[interrupted]{RESET}")
            except Exception as error:
                print(f"{RED}{explain(error)}{RESET}")
        usage_command(session, usage.usage_metadata)


if __name__ == "__main__":
    main()
