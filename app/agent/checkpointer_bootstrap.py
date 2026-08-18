"""Run once to create langgraph's checkpoint tables.
Run: python -m agent.checkpointer_bootstrap"""
from agent.checkpointer import setup_checkpointer_tables

if __name__ == "__main__":
    setup_checkpointer_tables()
    print("Checkpointer tables created.")
