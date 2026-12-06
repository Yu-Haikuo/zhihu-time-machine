from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints


class TrialRequest(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]


class Candidate(BaseModel):
    id: str
    year: int
    title: str
    author: str
    url: str
    text: str
    time_label: str
    created_year: int | None = None
    created_at: int | None = None
    votes: int | None = None
    comments: int | None = None
    discussion_size: int | None = None


class AnswerCard(BaseModel):
    year: int
    title: str
    author: str
    url: str
    summary: str
    time_label: str
    votes: int | None = None
    comments: int | None = None


class TrialCard(BaseModel):
    question: str
    contrast: str
    hot_topic: str | None = None
    early: AnswerCard
    late: AnswerCard


class TrialResponse(BaseModel):
    status: Literal["ok", "unsupported", "insufficient_evidence", "low_value"]
    message: str
    card: TrialCard | None = None
