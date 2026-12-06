
import os
from contextlib import contextmanager
from urllib.parse import quote

from dotenv import load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver

load_dotenv()


def build_postgres_uri() -> str:
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    database = os.environ["POSTGRES_DB"]
    username = quote(os.environ["POSTGRES_USER"], safe="")
    password = quote(os.environ["POSTGRES_PASSWORD"], safe="")

    return (
        f"postgresql://{username}:{password}"
        f"@{host}:{port}/{database}"
    )


@contextmanager
def open_checkpointer():
    uri = build_postgres_uri()

    with PostgresSaver.from_conn_string(uri) as checkpointer:
        checkpointer.setup()
        yield checkpointer