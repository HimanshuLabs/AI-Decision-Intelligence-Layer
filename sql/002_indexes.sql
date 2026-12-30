-- AI-Decision-Intelligence-Layer metadata indexes.
-- Purpose:
--   Keep lineage, retrieval replay, filtering, and operational audit queries fast.
--
-- This file intentionally contains only indexes.
-- Table definitions live in:
--   sql/001_metadata_schema.sql
--
-- Status: like the schema, a plan that nothing uses.

CREATE INDEX IF NOT EXISTS idx_documents_source_lookup
    ON project5_metadata.documents (
        source_project,
        source_system,
        source_entity,
        source_record_id
    );

CREATE INDEX IF NOT EXISTS idx_documents_event_timestamp
    ON project5_metadata.documents (
        event_timestamp
    );

CREATE INDEX IF NOT EXISTS idx_documents_domain_tag
    ON project5_metadata.documents (
        domain_tag
    );

CREATE INDEX IF NOT EXISTS idx_documents_document_hash
    ON project5_metadata.documents (
        document_hash
    );

CREATE INDEX IF NOT EXISTS idx_documents_metadata_gin
    ON project5_metadata.documents
    USING GIN (
        metadata
    );

CREATE INDEX IF NOT EXISTS idx_chunks_document_id
    ON project5_metadata.chunks (
        document_id
    );

CREATE INDEX IF NOT EXISTS idx_chunks_source_lookup
    ON project5_metadata.chunks (
        source_project,
        source_system,
        source_entity,
        source_record_id
    );

CREATE INDEX IF NOT EXISTS idx_chunks_event_timestamp
    ON project5_metadata.chunks (
        event_timestamp
    );

CREATE INDEX IF NOT EXISTS idx_chunks_domain_tag
    ON project5_metadata.chunks (
        domain_tag
    );

CREATE INDEX IF NOT EXISTS idx_chunks_chunk_hash
    ON project5_metadata.chunks (
        chunk_hash
    );

CREATE INDEX IF NOT EXISTS idx_chunks_embedding_model
    ON project5_metadata.chunks (
        embedding_model_name,
        embedding_model_version
    );

CREATE INDEX IF NOT EXISTS idx_chunks_metadata_gin
    ON project5_metadata.chunks
    USING GIN (
        metadata
    );

CREATE INDEX IF NOT EXISTS idx_embedding_jobs_pipeline_run
    ON project5_metadata.embedding_jobs (
        pipeline_run_id
    );

CREATE INDEX IF NOT EXISTS idx_embedding_jobs_status
    ON project5_metadata.embedding_jobs (
        status
    );

CREATE INDEX IF NOT EXISTS idx_embedding_jobs_source_project
    ON project5_metadata.embedding_jobs (
        source_project
    );

CREATE INDEX IF NOT EXISTS idx_vector_index_versions_name_status
    ON project5_metadata.vector_index_versions (
        index_name,
        status
    );

CREATE INDEX IF NOT EXISTS idx_vector_index_versions_model
    ON project5_metadata.vector_index_versions (
        embedding_model_name,
        embedding_model_version
    );

CREATE INDEX IF NOT EXISTS idx_retrieval_query_logs_request_id
    ON project5_metadata.retrieval_query_logs (
        request_id
    );

CREATE INDEX IF NOT EXISTS idx_retrieval_query_logs_query_hash
    ON project5_metadata.retrieval_query_logs (
        query_hash
    );

CREATE INDEX IF NOT EXISTS idx_retrieval_query_logs_status
    ON project5_metadata.retrieval_query_logs (
        status
    );

CREATE INDEX IF NOT EXISTS idx_retrieval_query_logs_filters_gin
    ON project5_metadata.retrieval_query_logs
    USING GIN (
        filters
    );

CREATE INDEX IF NOT EXISTS idx_retrieval_result_logs_query_id
    ON project5_metadata.retrieval_result_logs (
        retrieval_query_log_id
    );

CREATE INDEX IF NOT EXISTS idx_retrieval_result_logs_chunk_id
    ON project5_metadata.retrieval_result_logs (
        chunk_id
    );

CREATE INDEX IF NOT EXISTS idx_retrieval_result_logs_source_lookup
    ON project5_metadata.retrieval_result_logs (
        source_project,
        source_system,
        source_entity,
        source_record_id
    );

CREATE INDEX IF NOT EXISTS idx_answer_logs_query_id
    ON project5_metadata.answer_logs (
        retrieval_query_log_id
    );

CREATE INDEX IF NOT EXISTS idx_answer_logs_request_id
    ON project5_metadata.answer_logs (
        request_id
    );

CREATE INDEX IF NOT EXISTS idx_answer_logs_answer_mode
    ON project5_metadata.answer_logs (
        answer_mode
    );

CREATE INDEX IF NOT EXISTS idx_answer_logs_created_at
    ON project5_metadata.answer_logs (
        created_at
    );

CREATE INDEX IF NOT EXISTS idx_evaluation_runs_status
    ON project5_metadata.evaluation_runs (
        status
    );

CREATE INDEX IF NOT EXISTS idx_evaluation_runs_dataset_name
    ON project5_metadata.evaluation_runs (
        dataset_name
    );

CREATE INDEX IF NOT EXISTS idx_alert_events_status_severity
    ON project5_metadata.alert_events (
        status,
        severity
    );

CREATE INDEX IF NOT EXISTS idx_alert_events_component
    ON project5_metadata.alert_events (
        component
    );

CREATE INDEX IF NOT EXISTS idx_alert_events_created_at
    ON project5_metadata.alert_events (
        created_at
    );
