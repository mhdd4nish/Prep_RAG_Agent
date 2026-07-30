from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from agents.nodes import (
    retrieve_question,
    check_guardrail,
    execute_candidate_code,
    verify_technical_claim,
    evaluate_answer,
    decide_next,
    summarise_session
)

def route_after_decide(state: AgentState) -> str:

    action = state.get("next_action", "end")
    if action=="retry":
        return "check_guardrail"

    elif action=="advance":
        if state.get("topics_remaining"):
            return "retrieve_question"
        else:
            return "summarise_session"
    else:
        return "summarise_session"

def build_graph() -> StateGraph:
    """Constructs and compiles quiz loop"""
    builder = StateGraph(AgentState)

    builder.add_node("retrieve_question", retrieve_question)
    builder.add_node("check_guardrail", check_guardrail)
    builder.add_node("execute_candidate_code", execute_candidate_code)
    builder.add_node("verify_technical_claim", verify_technical_claim)
    builder.add_node("evaluate_answer", evaluate_answer)
    builder.add_node("decide_next", decide_next)
    builder.add_node("summarise_session", summarise_session)

    builder.add_edge(START, "retrieve_question")
    builder.add_edge("retrieve_question", "check_guardrail")
    builder.add_edge("check_guardrail", "execute_candidate_code")
    builder.add_edge("execute_candidate_code", "verify_technical_claim")
    builder.add_edge("verify_technical_claim", "evaluate_answer")
    builder.add_edge("evaluate_answer", "decide_next")

    builder.add_conditional_edges(
        "decide_next",
        route_after_decide,
        {
            "check_guardrail": "check_guardrail",
            "retrieve_question" : "retrieve_question",
            "summarise_session": "summarise_session",
        }
    )

    builder.add_edge("summarise_session", END)
    return builder.compile()