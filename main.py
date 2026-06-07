from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver


def main():
    checkpointer = MemorySaver()
    agent = create_agent(
        model="google_genai:gemini-3.5-flash",
        tools=[],
        system_prompt="You are a helpful assistant powered by Google Gemini.",
        checkpointer=checkpointer,
    )

    config = {"configurable": {"thread_id": "chat-session-1"}}
    print("Gemini Chat Interface (type 'quit' to exit)")
    print("-" * 40)

    while True:
        user_input = input("You: ").strip()
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config=config,
        )
        print(f"Gemini: {result['messages'][-1].content}\n")


if __name__ == "__main__":
    main()
