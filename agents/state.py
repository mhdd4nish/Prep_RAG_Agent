from typing import TypedDict

class AgentState(TypedDict):
    topic: str
    question: str
    retrieved_context: str

    raw_input: str
    sanitised_input: str
    guardrail_status: str
    guardrail_reason: str

    score: int
    feedback: str
    retry_count: int

    code_detected: bool
    code_execution_result: dict | None
    question_expects_code: bool | None

    web_verification_result: dict | None

    session_id: str
    topics_completed: list[str]
    topics_remaining: list[str]

    next_action: str 

