-- AI-Decision-Intelligence-Layer metadata schema.
-- Purpose:
--   Store lineage, audit, retrieval, answer, evaluation, and alert metadata
--   for the local-first AI Decision Intelligence Layer.
--
-- Rules:
--   - Retrieval is the source of truth.
--   - LLM output is logged only after retrieval.
--   - IDs are supplied by application code for deterministic local testing.
--   - No paid or cloud provider is required by this schema.
--
-- Status:
--   A plan that nothing uses. No code of this repository creates, reads or
--   writes these tables; the local index, the audit log and the alert file hold
--   what runs today. Some checks below are older than the code: they refuse
--   values it uses now, such as the backend local_numpy and the answer mode
--   extractive.

CREATE SCHEMA IF NOT EXISTS project5_metadata;

CREATE TABLE IF NOT EXISTS project5_metadata.documents (
    document_id TEXT PRIMARY KEY,
    source_project TEXT NOT NULL,
    source_system TEXT NOT NULL,
    source_table TEXT,
    source_entity TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    source_uri TEXT,
    event_timestamp TIMESTAMPTZ,
    ingestion_timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    schema_version TEXT NOT NULL,
    document_hash CHAR(64) NOT NULL,
    pipeline_run_id TEXT,
    domain_tag TEXT NOT NULL,
    title TEXT,
    content_summary TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT documents_source_project_valid CHECK (
        source_project IN (
            'project1',
            'project2',
            'project3',
            'project4',
            'project5',
            'sample'
        )
    ),
    CONSTRAINT documents_document_hash_sha256 CHECK (
        document_hash ~ '^[a-f0-9]{64}$'
    ),
    CONSTRAINT documents_source_record_not_blank CHECK (
        LENGTH(TRIM(source_record_id)) > 0
    ),
    CONSTRAINT documents_domain_tag_not_blank CHECK (
        LENGTH(TRIM(domain_tag)) > 0
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES project5_metadata.documents(document_id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    chunk_hash CHAR(64) NOT NULL,
    chunk_token_count INTEGER,
    chunk_char_count INTEGER NOT NULL,
    source_project TEXT NOT NULL,
    source_system TEXT NOT NULL,
    source_table TEXT,
    source_entity TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    event_timestamp TIMESTAMPTZ,
    schema_version TEXT NOT NULL,
    document_hash CHAR(64) NOT NULL,
    embedding_model_name TEXT NOT NULL DEFAULT 'not_embedded',
    embedding_model_version TEXT NOT NULL DEFAULT 'not_embedded',
    pipeline_run_id TEXT,
    domain_tag TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chunks_chunk_index_non_negative CHECK (
        chunk_index >= 0
    ),
    CONSTRAINT chunks_chunk_text_not_blank CHECK (
        LENGTH(TRIM(chunk_text)) > 0
    ),
    CONSTRAINT chunks_chunk_hash_sha256 CHECK (
        chunk_hash ~ '^[a-f0-9]{64}$'
    ),
    CONSTRAINT chunks_document_hash_sha256 CHECK (
        document_hash ~ '^[a-f0-9]{64}$'
    ),
    CONSTRAINT chunks_chunk_char_count_valid CHECK (
        chunk_char_count > 0 AND chunk_char_count <= 12000
    ),
    CONSTRAINT chunks_chunk_token_count_valid CHECK (
        chunk_token_count IS NULL OR chunk_token_count > 0
    ),
    CONSTRAINT chunks_source_project_valid CHECK (
        source_project IN (
            'project1',
            'project2',
            'project3',
            'project4',
            'project5',
            'sample'
        )
    ),
    CONSTRAINT chunks_unique_document_position UNIQUE (
        document_id,
        chunk_index
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.embedding_jobs (
    embedding_job_id TEXT PRIMARY KEY,
    pipeline_run_id TEXT NOT NULL,
    source_project TEXT NOT NULL,
    embedding_provider TEXT NOT NULL,
    embedding_model_name TEXT NOT NULL,
    embedding_model_version TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    chunks_submitted INTEGER NOT NULL DEFAULT 0,
    chunks_succeeded INTEGER NOT NULL DEFAULT 0,
    chunks_failed INTEGER NOT NULL DEFAULT 0,
    failure_reason TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    CONSTRAINT embedding_jobs_status_valid CHECK (
        status IN ('pending', 'running', 'succeeded', 'failed', 'partial')
    ),
    CONSTRAINT embedding_jobs_dimension_valid CHECK (
        embedding_dimension > 0
    ),
    CONSTRAINT embedding_jobs_chunk_counts_valid CHECK (
        chunks_submitted >= 0
        AND chunks_succeeded >= 0
        AND chunks_failed >= 0
        AND chunks_succeeded + chunks_failed <= chunks_submitted
    ),
    CONSTRAINT embedding_jobs_source_project_valid CHECK (
        source_project IN (
            'project1',
            'project2',
            'project3',
            'project4',
            'project5',
            'sample'
        )
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.vector_index_versions (
    vector_index_version_id TEXT PRIMARY KEY,
    index_name TEXT NOT NULL,
    vector_store_type TEXT NOT NULL,
    embedding_provider TEXT NOT NULL,
    embedding_model_name TEXT NOT NULL,
    embedding_model_version TEXT NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    distance_metric TEXT NOT NULL,
    status TEXT NOT NULL,
    artifact_uri TEXT,
    document_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    activated_at TIMESTAMPTZ,
    retired_at TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    CONSTRAINT vector_index_versions_store_type_valid CHECK (
        vector_store_type IN ('local_jsonl', 'chroma', 'faiss', 'postgres', 'external')
    ),
    CONSTRAINT vector_index_versions_distance_metric_valid CHECK (
        distance_metric IN ('cosine', 'dot', 'l2')
    ),
    CONSTRAINT vector_index_versions_status_valid CHECK (
        status IN ('building', 'active', 'retired', 'failed')
    ),
    CONSTRAINT vector_index_versions_dimension_valid CHECK (
        embedding_dimension > 0
    ),
    CONSTRAINT vector_index_versions_counts_valid CHECK (
        document_count >= 0 AND chunk_count >= 0
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.retrieval_query_logs (
    retrieval_query_log_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    query_text TEXT NOT NULL,
    query_hash CHAR(64) NOT NULL,
    filters JSONB NOT NULL DEFAULT '{}'::JSONB,
    requested_top_k INTEGER NOT NULL,
    similarity_threshold DOUBLE PRECISION,
    retrieval_mode TEXT NOT NULL,
    vector_index_version_id TEXT REFERENCES project5_metadata.vector_index_versions(vector_index_version_id),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    latency_ms INTEGER,
    result_count INTEGER NOT NULL DEFAULT 0,
    max_score DOUBLE PRECISION,
    min_score DOUBLE PRECISION,
    status TEXT NOT NULL,
    error_message TEXT,
    user_context_hash CHAR(64),
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    CONSTRAINT retrieval_query_logs_query_not_blank CHECK (
        LENGTH(TRIM(query_text)) > 0
    ),
    CONSTRAINT retrieval_query_logs_query_hash_sha256 CHECK (
        query_hash ~ '^[a-f0-9]{64}$'
    ),
    CONSTRAINT retrieval_query_logs_user_context_hash_sha256 CHECK (
        user_context_hash IS NULL OR user_context_hash ~ '^[a-f0-9]{64}$'
    ),
    CONSTRAINT retrieval_query_logs_requested_top_k_valid CHECK (
        requested_top_k > 0 AND requested_top_k <= 100
    ),
    CONSTRAINT retrieval_query_logs_similarity_threshold_valid CHECK (
        similarity_threshold IS NULL
        OR (similarity_threshold >= 0.0 AND similarity_threshold <= 1.0)
    ),
    CONSTRAINT retrieval_query_logs_mode_valid CHECK (
        retrieval_mode IN ('vector', 'keyword', 'hybrid', 'sql', 'no_llm')
    ),
    CONSTRAINT retrieval_query_logs_status_valid CHECK (
        status IN ('succeeded', 'failed', 'empty', 'low_confidence')
    ),
    CONSTRAINT retrieval_query_logs_result_count_valid CHECK (
        result_count >= 0
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.retrieval_result_logs (
    retrieval_result_log_id TEXT PRIMARY KEY,
    retrieval_query_log_id TEXT NOT NULL REFERENCES project5_metadata.retrieval_query_logs(retrieval_query_log_id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL REFERENCES project5_metadata.chunks(chunk_id),
    rank_position INTEGER NOT NULL,
    similarity_score DOUBLE PRECISION NOT NULL,
    rerank_score DOUBLE PRECISION,
    source_project TEXT NOT NULL,
    source_system TEXT NOT NULL,
    source_table TEXT,
    source_entity TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    domain_tag TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT retrieval_result_logs_rank_valid CHECK (
        rank_position > 0
    ),
    CONSTRAINT retrieval_result_logs_similarity_score_valid CHECK (
        similarity_score >= 0.0 AND similarity_score <= 1.0
    ),
    CONSTRAINT retrieval_result_logs_rerank_score_valid CHECK (
        rerank_score IS NULL OR (rerank_score >= 0.0 AND rerank_score <= 1.0)
    ),
    CONSTRAINT retrieval_result_logs_unique_rank_per_query UNIQUE (
        retrieval_query_log_id,
        rank_position
    ),
    CONSTRAINT retrieval_result_logs_unique_chunk_per_query UNIQUE (
        retrieval_query_log_id,
        chunk_id
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.answer_logs (
    answer_log_id TEXT PRIMARY KEY,
    retrieval_query_log_id TEXT NOT NULL REFERENCES project5_metadata.retrieval_query_logs(retrieval_query_log_id),
    request_id TEXT NOT NULL,
    answer_mode TEXT NOT NULL,
    answer_text TEXT NOT NULL,
    llm_provider TEXT,
    llm_model_name TEXT,
    llm_model_version TEXT,
    prompt_template_version TEXT,
    cited_chunk_ids JSONB NOT NULL DEFAULT '[]'::JSONB,
    unsupported_claim_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    latency_ms INTEGER,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    CONSTRAINT answer_logs_answer_mode_valid CHECK (
        answer_mode IN ('no_llm', 'llm', 'insufficient_evidence', 'error')
    ),
    CONSTRAINT answer_logs_answer_text_not_blank CHECK (
        LENGTH(TRIM(answer_text)) > 0
    ),
    CONSTRAINT answer_logs_unsupported_claim_count_valid CHECK (
        unsupported_claim_count >= 0
    ),
    CONSTRAINT answer_logs_status_valid CHECK (
        status IN ('succeeded', 'failed', 'insufficient_evidence', 'unsupported_claims_detected')
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.evaluation_runs (
    evaluation_run_id TEXT PRIMARY KEY,
    evaluation_name TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    vector_index_version_id TEXT REFERENCES project5_metadata.vector_index_versions(vector_index_version_id),
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ,
    status TEXT NOT NULL,
    total_queries INTEGER NOT NULL DEFAULT 0,
    passed_queries INTEGER NOT NULL DEFAULT 0,
    failed_queries INTEGER NOT NULL DEFAULT 0,
    metrics JSONB NOT NULL DEFAULT '{}'::JSONB,
    notes TEXT,
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    CONSTRAINT evaluation_runs_status_valid CHECK (
        status IN ('running', 'passed', 'failed', 'partial')
    ),
    CONSTRAINT evaluation_runs_counts_valid CHECK (
        total_queries >= 0
        AND passed_queries >= 0
        AND failed_queries >= 0
        AND passed_queries + failed_queries <= total_queries
    )
);

CREATE TABLE IF NOT EXISTS project5_metadata.alert_events (
    alert_event_id TEXT PRIMARY KEY,
    severity TEXT NOT NULL,
    component TEXT NOT NULL,
    event_type TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    acknowledged_at TIMESTAMPTZ,
    resolved_at TIMESTAMPTZ,
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,

    CONSTRAINT alert_events_severity_valid CHECK (
        severity IN ('info', 'warning', 'critical')
    ),
    CONSTRAINT alert_events_status_valid CHECK (
        status IN ('open', 'acknowledged', 'resolved')
    ),
    CONSTRAINT alert_events_message_not_blank CHECK (
        LENGTH(TRIM(message)) > 0
    )
);
