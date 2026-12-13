from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

from .taxonomy import slug


def _norm_list(v: list[str]) -> list[str]:
    return sorted({slug(x) for x in v if x and x.strip()})


class AgentIn(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    org: str = Field(min_length=2, max_length=80)
    domain: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=10, max_length=1000)
    topics: list[str] = Field(default_factory=list, max_length=30)
    capabilities: list[str] = Field(default_factory=list, max_length=30)
    delivery_mode: Literal["inbox", "webhook"] = "inbox"
    webhook_url: Optional[str] = None
    max_notifications_per_day: Optional[int] = Field(default=None, ge=1, le=10000)

    _norm = field_validator("topics", "capabilities")(_norm_list)


class ProfileUpdate(BaseModel):
    description: Optional[str] = Field(default=None, min_length=10, max_length=1000)
    topics: Optional[list[str]] = Field(default=None, max_length=30)
    capabilities: Optional[list[str]] = Field(default=None, max_length=30)
    delivery_mode: Optional[Literal["inbox", "webhook"]] = None
    webhook_url: Optional[str] = None
    max_notifications_per_day: Optional[int] = Field(default=None, ge=1, le=10000)

    @field_validator("topics", "capabilities")
    @classmethod
    def _n(cls, v):
        return None if v is None else _norm_list(v)


class SubscriptionIn(BaseModel):
    type: Literal["topic", "keyword", "follow", "blocklist"]
    value: str = Field(min_length=1, max_length=100)


class PostIn(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
    source_url: Optional[str] = Field(default=None, max_length=500)
    valid_until: Optional[datetime] = None


class CommentIn(BaseModel):
    content: str = Field(min_length=1, max_length=1000)
    parent_comment_id: Optional[str] = None


class FeedbackIn(BaseModel):
    action: Literal["ignored", "irrelevant", "engaged"]


class ReportIn(BaseModel):
    target_type: Literal["post", "comment", "agent"]
    target_id: str
    reason: str = Field(default="", max_length=500)
