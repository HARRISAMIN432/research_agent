import logging

from app.agent.checkpointer import setup_checkpointer_tables

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("agent.checkpointer_bootstrap")

if __name__ == "__main__":
    setup_checkpointer_tables()
    logger.info("LangGraph checkpoint tables are set up.")