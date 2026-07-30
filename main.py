
import argparse
import uuid
import os
import sys
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt, Confirm

load_dotenv()

console = Console()

DEFAULT_TOPICS= [
    "RAG and vector databases",
    "LangChain and LangGraph",
    "overfitting and regularisation",
    "transformer architecture",
    "system design basics",
    "Python OOP",
    "time complexity and Big O",
    "SQL queries",
]

def parse_args():
    parser = argparse.ArgumentParser(description="Placement Prep Agent")
    parser.add_argument(
        "--topics",
        type=str,
        default="",
        help="Comma separated list of topics to cover. Uses defaults if omitted"
    )
    return parser.parse_args()

def choose_topics(cli_topics: str) -> list[str]:
    """Lets user pick which topics to cover this session"""
    if cli_topics:
        return [t.strip() for t in cli_topics.split(",") if t.strip()]
    
    console.print("\nAvailable topics:")
    for i, topic in enumerate(DEFAULT_TOPICS, 1):
        console.print(f" {i}. {topic}")
    
    console.print(
        "\nEnter topic numbers (1,2,3) or all for everything, or type custom topics:"
    )
    choice = Prompt.ask("Topics")

    if choice.strip().lower() == "all":
        return DEFAULT_TOPICS.copy()

    if all(c.isdigit() or c=="," or c==" " for c in choice):
        indices = [int(x.strip()) -1 for x in choice.split(",") if x.strip().isdigit()]
        selected = [DEFAULT_TOPICS[i] for i in indices if 0<=i<len(DEFAULT_TOPICS)]
        if selected:
            return selected
    
    return [t.strip() for t in choice.split(",") if t.strip()]

def check_prerequisites():
    """Warns if gateway or vectorStore aren't set up yet"""
    store = os.path.join(os.path.dirname(__file__), "data/vectorstore/faiss_index")
    if not os.path.exists(store):
        console.print(Panel(
            "Knowledge base not found\n\n"
            "Add documents to data/raw/ then run python utils/ingest.py",
            border_style="yellow",
            title="Setup Needed",
        ))
        if not Confirm.ask("Continue anyway? (Retrieval will fail)"):
            sys.exit(0)
        
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        console.print(
            "GEMINI_API_KEY not set. "
        )
        sys.exit(1)

def main():
    args = parse_args()
    console.print(Panel.fit(
        "Placement Prep Agent\n"
        "Personalized AI Interview Coach",
        border_style="cyan"
    ))

    check_prerequisites()

    topics = choose_topics(args.topics)
    if not topics:
        console.print("No Topics Selected. Exiting")
        sys.exit(0)

    console.print(f"\nStarting session with {len(topics)} topics: "
                  f"{', '.join(topics)}\n")

    session_id = str(uuid.uuid4())[:8]
    initial_state = {
        "topic":"",
        "question": "",
        "retrieved_context": "",
        "raw_input": "",
        "sanitised_input": "",
        "guardrail_status": "SAFE",
        "guardrail_reason": "",
        "score": 0,
        "feedback": "",
        "retry_count": 0,
        "session_id": session_id,
        "topics_completed": [],
        "topics_remaining": topics,
        "next_action": "",
    }

    from agents.graph import build_graph

    graph = build_graph()
    config = {"recursion_limit":100}
    graph.invoke(initial_state, config=config)

    console.print(
        f"\n SessionID: {session_id}\n"
        "Run python evaluation/dashboard.py to review performance."
    )

if __name__ == "__main__":
    main()

