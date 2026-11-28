"""Fixtures for the data layer review tests; each test gets its own PostgreSQL schema."""

import uuid

import pytest
from data_review_helpers import ROOT, URL
from sqlalchemy import create_engine, text


@pytest.fixture
def engine():
    admin = create_engine(URL)
    schema = "review_" + uuid.uuid4().hex[:12]
    with admin.begin() as c:
        c.execute(text(f'CREATE SCHEMA "{schema}"'))
    eng = create_engine(URL, connect_args={"options": f"-csearch_path={schema}"}, pool_size=10)
    ddl = (ROOT / "sql/001_initial_schema.sql").read_text()
    ddl = ddl.replace("BEGIN;", "").replace("COMMIT;", "")
    try:
        with eng.begin() as c:
            for st in ddl.split(";"):
                if st.strip():
                    c.exec_driver_sql(st)
        yield eng
    finally:
        eng.dispose()
        with admin.begin() as c:
            c.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        admin.dispose()
