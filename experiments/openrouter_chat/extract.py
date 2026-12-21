import time
from typing import Literal

from langchain_core.exceptions import ModelRefusalError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator

Method = Literal["function_calling", "json_schema"]
METHODS: tuple[Method, ...] = ("function_calling", "json_schema")

SYSTEM = SystemMessage(
    "Extract the job post from the user's text. "
    "If the text is not a job advertisement, set is_job_post to false, "
    "explain why in reason, and set every other field to null or an empty list. "
    "Never invent values that are not in the text."
)


class JobPost(BaseModel):
    """A job post extracted from pasted text."""

    model_config = ConfigDict(extra="forbid")

    is_job_post: bool = Field(
        description="True only if the text is a job advertisement"
    )
    reason: str = Field(
        description="One sentence on why the text is or is not a job post"
    )
    title: str | None = Field(description="Job title, or null")
    company: str | None = Field(description="Hiring company, or null")
    salary: str | None = Field(
        description="Salary or range exactly as written, or null if not stated"
    )
    skills: list[str] = Field(
        description="Skills, tools and technologies the job asks for"
    )

    @model_validator(mode="after")
    def job_post_has_title_and_company(self) -> JobPost:
        if self.is_job_post and not (self.title and self.company):
            raise ValueError("a job post must have both a title and a company")
        return self


class NotAJobPostError(Exception):
    pass


class NoStructuredOutputError(Exception):
    pass


class Extraction(BaseModel):
    method: Method
    job: JobPost
    raw: AIMessage
    seconds: float


def extractor(model: BaseChatModel, method: Method):
    strict = {"strict": True} if method == "json_schema" else {}
    return model.with_structured_output(
        JobPost, method=method, include_raw=True, **strict
    )


def check(method: Method, result: dict, seconds: float) -> Extraction:
    if error := result["parsing_error"]:
        if isinstance(error, ModelRefusalError):
            raise error
        raise NoStructuredOutputError(
            f"{method}: output did not match JobPost: {error}"
        ) from error
    job = result["parsed"]
    if job is None:
        raise NoStructuredOutputError(f"{method}: model returned no structured output")
    if not job.is_job_post:
        raise NotAJobPostError(f"not a job post: {job.reason}")
    return Extraction(method=method, job=job, raw=result["raw"], seconds=seconds)


def extract(model: BaseChatModel, text: str, method: Method) -> Extraction:
    start = time.perf_counter()
    result = extractor(model, method).invoke([SYSTEM, HumanMessage(text)])
    return check(method, result, time.perf_counter() - start)


def extract_many(
    model: BaseChatModel, texts: list[str], method: Method, max_concurrency: int = 4
) -> list[Extraction | Exception]:
    start = time.perf_counter()
    results = extractor(model, method).batch(
        [[SYSTEM, HumanMessage(text)] for text in texts],
        config={"max_concurrency": max_concurrency},
        return_exceptions=True,
    )
    seconds = time.perf_counter() - start
    out: list[Extraction | Exception] = []
    for result in results:
        if isinstance(result, Exception):
            out.append(result)
            continue
        try:
            out.append(check(method, result, seconds))
        except Exception as error:
            out.append(error)
    return out
