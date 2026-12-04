from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional

DESCRIPTOR: _descriptor.FileDescriptor

class SolveRequest(_message.Message):
    __slots__ = ("question", "uid", "dataset", "deadline_s", "tag")
    QUESTION_FIELD_NUMBER: _ClassVar[int]
    UID_FIELD_NUMBER: _ClassVar[int]
    DATASET_FIELD_NUMBER: _ClassVar[int]
    DEADLINE_S_FIELD_NUMBER: _ClassVar[int]
    TAG_FIELD_NUMBER: _ClassVar[int]
    question: str
    uid: str
    dataset: str
    deadline_s: float
    tag: str
    def __init__(self, question: _Optional[str] = ..., uid: _Optional[str] = ..., dataset: _Optional[str] = ..., deadline_s: _Optional[float] = ..., tag: _Optional[str] = ...) -> None: ...

class SolveReply(_message.Message):
    __slots__ = ("tag", "status", "answer", "answers_used", "tokens", "latency_s", "on_time", "correct_if_known", "decisions")
    TAG_FIELD_NUMBER: _ClassVar[int]
    STATUS_FIELD_NUMBER: _ClassVar[int]
    ANSWER_FIELD_NUMBER: _ClassVar[int]
    ANSWERS_USED_FIELD_NUMBER: _ClassVar[int]
    TOKENS_FIELD_NUMBER: _ClassVar[int]
    LATENCY_S_FIELD_NUMBER: _ClassVar[int]
    ON_TIME_FIELD_NUMBER: _ClassVar[int]
    CORRECT_IF_KNOWN_FIELD_NUMBER: _ClassVar[int]
    DECISIONS_FIELD_NUMBER: _ClassVar[int]
    tag: str
    status: str
    answer: str
    answers_used: int
    tokens: float
    latency_s: float
    on_time: bool
    correct_if_known: bool
    decisions: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, tag: _Optional[str] = ..., status: _Optional[str] = ..., answer: _Optional[str] = ..., answers_used: _Optional[int] = ..., tokens: _Optional[float] = ..., latency_s: _Optional[float] = ..., on_time: _Optional[bool] = ..., correct_if_known: _Optional[bool] = ..., decisions: _Optional[_Iterable[str]] = ...) -> None: ...

class HealthRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class HealthReply(_message.Message):
    __slots__ = ("ok", "backend", "policies", "max_batch")
    class PoliciesEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    OK_FIELD_NUMBER: _ClassVar[int]
    BACKEND_FIELD_NUMBER: _ClassVar[int]
    POLICIES_FIELD_NUMBER: _ClassVar[int]
    MAX_BATCH_FIELD_NUMBER: _ClassVar[int]
    ok: bool
    backend: str
    policies: _containers.ScalarMap[str, str]
    max_batch: int
    def __init__(self, ok: _Optional[bool] = ..., backend: _Optional[str] = ..., policies: _Optional[_Mapping[str, str]] = ..., max_batch: _Optional[int] = ...) -> None: ...
