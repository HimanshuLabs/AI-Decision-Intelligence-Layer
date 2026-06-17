from pathlib import Path

from project5_ai.storage.metadata_store import MetadataStore, get_sql_schema_paths


def test_metadata_sql_files_exist() -> None:
    schema_path, indexes_path = get_sql_schema_paths()

    assert schema_path == Path("sql/001_metadata_schema.sql")
    assert indexes_path == Path("sql/002_indexes.sql")
    assert schema_path.exists()
    assert indexes_path.exists()


def test_metadata_store_import_has_no_db_side_effects() -> None:
    store = MetadataStore()

    assert store.__class__.__name__ == "MetadataStore"


def test_metadata_schema_defines_required_tables() -> None:
    schema_sql = Path("sql/001_metadata_schema.sql").read_text(encoding="utf-8")

    required_tables = [
        "documents",
        "chunks",
        "embedding_jobs",
        "vector_index_versions",
        "retrieval_query_logs",
        "retrieval_result_logs",
        "answer_logs",
        "evaluation_runs",
        "alert_events",
    ]

    for table_name in required_tables:
        assert (
            f"CREATE TABLE IF NOT EXISTS project5_metadata.{table_name}"
            in schema_sql
        )


def test_metadata_schema_defines_required_lineage_terms() -> None:
    schema_sql = Path("sql/001_metadata_schema.sql").read_text(encoding="utf-8")

    required_terms = [
        "source_project",
        "source_system",
        "source_record_id",
        "event_timestamp",
        "schema_version",
        "document_hash",
        "embedding_model_name",
        "embedding_model_version",
        "pipeline_run_id",
        "domain_tag",
        "unsupported_claim_count",
    ]

    for term in required_terms:
        assert term in schema_sql


def test_metadata_index_file_defines_expected_index_count() -> None:
    indexes_sql = Path("sql/002_indexes.sql").read_text(encoding="utf-8")

    assert indexes_sql.count("CREATE INDEX IF NOT EXISTS") == 33


def test_get_sql_schema_paths_accepts_custom_sql_directory() -> None:
    schema_path, indexes_path = get_sql_schema_paths(Path("custom_sql"))

    assert schema_path == Path("custom_sql/001_metadata_schema.sql")
    assert indexes_path == Path("custom_sql/002_indexes.sql")
