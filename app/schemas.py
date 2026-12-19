"""Response schemas of the /v1 product API (Stage 11 step 4).

They document the contract in OpenAPI and check every response against it.
Each model declares the fields clients rely on; `extra="allow"` keeps the
diagnostic fields (check records, usage breakdowns) without freezing their
shape, so adding a diagnostic field is not a breaking change, while removing
or retyping a declared field fails the tests.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict

AnswerStatus = Literal["answered", "abstained", "corrected", "ambiguous", "conflict"]


class Open(BaseModel):
    model_config = ConfigDict(extra="allow")


class Page(Open):
    total: int
    limit: int
    offset: int


# ------------------------------------------------------------------ errors


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: str
    details: Optional[Any] = None


class ErrorOut(BaseModel):
    error: ErrorDetail


def error_responses(*statuses: int) -> Dict[int, Dict[str, Any]]:
    text = {
        400: "Invalid value",
        401: "Missing, invalid or revoked API key or session",
        403: "The caller's role does not allow this",
        404: "Not found (or not the caller's)",
        409: "Conflicts with the current state",
        413: "Too large",
        415: "Unsupported file type",
        422: "Request validation failed",
        429: "Rate limit or model quota reached; see Retry-After",
        502: "The model returned an unusable response",
        503: "The model is unavailable",
        504: "The model timed out",
    }
    return {s: {"model": ErrorOut, "description": text.get(s, "Error")} for s in statuses}


COMMON_ERRORS = error_responses(401, 422, 429)


# ------------------------------------------------------------------ knowledge bases and documents


class KnowledgeBaseOut(Open):
    id: str
    workspace_id: str
    name: str
    description: str
    embedding_model: str
    embedding_dim: int
    settings: Dict[str, Any]
    created_at: str
    updated_at: Optional[str] = None


class KnowledgeBaseList(Page):
    count: int
    knowledge_bases: List[KnowledgeBaseOut]


class KnowledgeBaseDeleted(Open):
    kb_id: str
    name: str
    documents_removed: int
    chunks_removed: int
    vectors_removed: int


class DocumentOut(Open):
    id: str
    kb_id: str
    filename: str
    media_type: str
    size_bytes: int
    status: Literal["pending", "processing", "completed", "failed", "deleting"]
    title: Optional[str] = None
    page_count: Optional[int] = None
    chunk_count: int
    version: int = 1
    replaces: Optional[str] = None
    error: Optional[str] = None
    created_at: str
    updated_at: str


class DocumentList(Page):
    count: int
    documents: List[DocumentOut]


class JobOut(Open):
    id: str
    document_id: str
    kind: str
    status: str


class UploadOut(Open):
    document: DocumentOut
    job: Optional[JobOut] = None
    duplicate: bool


# ------------------------------------------------------------------ answers


class Citation(Open):
    id: int
    chunk_id: str
    document_id: Optional[str] = None
    filename: Optional[str] = None
    title: Optional[str] = None
    page: Optional[int] = None
    section: Optional[str] = None
    quote: str


class Fact(Open):
    text: str
    citations: List[int]


class Uncertain(Fact):
    why: str


class CitedDocument(Open):
    document_id: Optional[str] = None
    filename: Optional[str] = None
    title: Optional[str] = None
    citations: List[int]


class AnswerOut(Open):
    answer_id: str
    question: str
    kb_id: str
    answer: str
    status: AnswerStatus
    abstained: bool
    reason: Optional[str]  # always present; null when answered
    facts: List[Fact]
    uncertain: List[Uncertain]
    citations: List[Citation]
    documents: List[CitedDocument]
    multi_document: bool
    checks: Dict[str, Any]
    loop: Dict[str, Any]
    usage: Dict[str, Any]
    model: Dict[str, Any]
    limits: Dict[str, Any]
    warnings: List[str]
    versions: Dict[str, Any]
    latency_ms: float
    trace_stored: bool


class AskOut(AnswerOut):
    conversation_id: str
    message_id: str
    effective_question: str
    context_from: Optional[str] = None


# ------------------------------------------------------------------ conversations, history, feedback


class ConversationOut(Open):
    id: str
    kb_id: str
    title: str
    owner: Optional[str] = None
    message_count: int
    created_at: str
    updated_at: str


class ConversationList(Page):
    conversations: List[ConversationOut]


class MessageOut(Open):
    id: str
    conversation_id: str
    kb_id: str
    question: str
    effective_question: str
    context_from: Optional[str] = None
    answer: str
    status: AnswerStatus
    reason: Optional[str] = None
    response: Dict[str, Any]
    trace_id: Optional[str] = None
    created_at: str


class FeedbackOut(Open):
    id: str
    message_id: str
    kind: Literal["rating", "unsupported"]
    rating: Optional[Literal["up", "down"]] = None
    comment: str
    claim: Optional[str] = None
    status: Literal["recorded", "open", "reviewed", "dismissed"]
    created_at: str


class ConversationMessage(MessageOut):
    feedback: List[FeedbackOut] = []  # the caller's own rating and reports on this message


class ConversationDetail(ConversationOut):
    messages: List[ConversationMessage]
    messages_total: int
    limit: int
    offset: int


class MessageDetail(MessageOut):
    feedback: List[FeedbackOut]


class HistoryOut(Page):
    messages: List[MessageOut]


class FeedbackQueue(Page):
    summary: Dict[str, Any]
    feedback: List[FeedbackOut]


# ------------------------------------------------------------------ keys


class ApiKeyOut(Open):
    id: str
    name: str
    role: Literal["admin", "user"]
    user_id: Optional[str] = None
    prefix: str
    created_at: str
    last_used_at: Optional[str] = None
    revoked_at: Optional[str] = None


class ApiKeyCreated(ApiKeyOut):
    key: str


class ApiKeyList(Page):
    api_keys: List[ApiKeyOut]


# ------------------------------------------------------------------ retrieval


class EvidenceOut(Open):
    node_id: str
    text: str
    origin: str
    rank: Optional[int] = None
    score: Optional[float] = None
    hop: Optional[int] = None
    source: Optional[Dict[str, Any]] = None


class RetrievalOut(Open):
    query: str
    mode: Literal["vector", "graph", "hybrid"]
    kb_id: str
    evidence: List[EvidenceOut]
    warnings: List[str]
    truncated: bool
    config: Dict[str, Any]
    filters: Dict[str, Any]
    timings_ms: Dict[str, float]


# ------------------------------------------------------------------ accounts and workspaces (Stage 13)

WorkspaceRole = Literal["viewer", "editor", "owner"]


class UserOut(Open):
    id: str
    email: Optional[str] = None
    name: str
    role: Literal["admin", "user"]
    created_at: str
    last_login_at: Optional[str] = None
    disabled_at: Optional[str] = None


class UserCreated(UserOut):
    password: Optional[str] = None


class UserList(Page):
    users: List[UserOut]


class SessionOut(Open):
    token: str
    expires_at: str
    user: UserOut


class WorkspaceOut(Open):
    id: str
    name: str
    personal_of: Optional[str] = None
    role: Optional[WorkspaceRole] = None
    members: Optional[int] = None
    knowledge_bases: Optional[int] = None
    created_at: str
    updated_at: str


class WorkspaceList(Open):
    workspaces: List[WorkspaceOut]


class MemberOut(Open):
    user_id: str
    name: str
    email: Optional[str] = None
    role: WorkspaceRole
    created_at: str


class WorkspaceDetail(WorkspaceOut):
    member_list: List[MemberOut]


class AuditEventOut(Open):
    id: str
    at: str
    actor_id: Optional[str] = None
    actor_kind: Optional[str] = None
    action: str
    outcome: str
    target_type: Optional[str] = None
    target_id: Optional[str] = None
    workspace_id: Optional[str] = None
    ip: Optional[str] = None
    request_id: Optional[str] = None
    details: Dict[str, Any]


class AuditList(Page):
    events: List[AuditEventOut]
