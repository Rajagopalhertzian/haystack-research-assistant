-- Database initialization script for Haystack Research Assistant
-- Run on PostgreSQL with pgvector extension

-- Enable required extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgvector";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";

-- Create schemas
CREATE SCHEMA IF NOT EXISTS research;
CREATE SCHEMA IF NOT EXISTS ingestion;
CREATE SCHEMA IF NOT EXISTS evaluation;

-- Set search path
ALTER DATABASE haystack_research SET search_path = research, ingestion, evaluation, public;

-- ============================================
-- CORE TABLES (research schema)
-- ============================================

-- Papers table
CREATE TABLE IF NOT EXISTS research.papers (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    arxiv_id VARCHAR(50) UNIQUE,
    pmid VARCHAR(50) UNIQUE,
    patent_id VARCHAR(50) UNIQUE,
    doi VARCHAR(100),
    title TEXT NOT NULL,
    abstract TEXT,
    authors JSONB NOT NULL DEFAULT '[]',
    categories JSONB NOT NULL DEFAULT '[]',
    keywords JSONB NOT NULL DEFAULT '[]',
    venue VARCHAR(200),
    year INTEGER,
    publication_date TIMESTAMPTZ,
    pdf_url TEXT,
    source VARCHAR(50) NOT NULL,  -- arxiv, pubmed, patent, web, local
    source_metadata JSONB NOT NULL DEFAULT '{}',
    page_count INTEGER,
    language VARCHAR(10) DEFAULT 'en',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    indexed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_papers_arxiv_id ON research.papers(arxiv_id);
CREATE INDEX IF NOT EXISTS idx_papers_pmid ON research.papers(pmid);
CREATE INDEX IF NOT EXISTS idx_papers_doi ON research.papers(doi);
CREATE INDEX IF NOT EXISTS idx_papers_source ON research.papers(source);
CREATE INDEX IF NOT EXISTS idx_papers_year ON research.papers(year);
CREATE INDEX IF NOT EXISTS idx_papers_categories ON research.papers USING GIN (categories);
CREATE INDEX IF NOT EXISTS idx_papers_created_at ON research.papers(created_at);
CREATE INDEX IF NOT EXISTS idx_papers_title_trgm ON research.papers USING GIN (title gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_papers_abstract_trgm ON research.papers USING GIN (abstract gin_trgm_ops);

-- Paper chunks table
CREATE TABLE IF NOT EXISTS research.paper_chunks (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    paper_id UUID NOT NULL REFERENCES research.papers(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    section VARCHAR(100),
    section_path JSONB NOT NULL DEFAULT '[]',
    citations JSONB NOT NULL DEFAULT '[]',
    has_table BOOLEAN DEFAULT false,
    has_figure BOOLEAN DEFAULT false,
    formulas JSONB NOT NULL DEFAULT '[]',
    token_count INTEGER,
    char_count INTEGER,
    modality VARCHAR(20) DEFAULT 'text',  -- text, table, figure
    metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunks_paper_id ON research.paper_chunks(paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_modality ON research.paper_chunks(modality);
CREATE INDEX IF NOT EXISTS idx_chunks_section ON research.paper_chunks(section);
CREATE INDEX IF NOT EXISTS idx_chunks_content_trgm ON research.paper_chunks USING GIN (content gin_trgm_ops);

-- Tables extracted from papers
CREATE TABLE IF NOT EXISTS research.tables (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    paper_id UUID NOT NULL REFERENCES research.papers(id) ON DELETE CASCADE,
    chunk_id UUID REFERENCES research.paper_chunks(id) ON DELETE SET NULL,
    page_number INTEGER,
    table_index INTEGER,
    caption TEXT,
    headers JSONB NOT NULL DEFAULT '[]',
    rows JSONB NOT NULL DEFAULT '[]',
    row_count INTEGER DEFAULT 0,
    col_count INTEGER DEFAULT 0,
    context_before TEXT,
    context_after TEXT,
    extraction_confidence FLOAT,
    metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tables_paper_id ON research.tables(paper_id);
CREATE INDEX IF NOT EXISTS idx_tables_chunk_id ON research.tables(chunk_id);
CREATE INDEX IF NOT EXISTS idx_tables_caption_trgm ON research.tables USING GIN (caption gin_trgm_ops);

-- Figures extracted from papers
CREATE TABLE IF NOT EXISTS research.figures (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    paper_id UUID NOT NULL REFERENCES research.papers(id) ON DELETE CASCADE,
    chunk_id UUID REFERENCES research.paper_chunks(id) ON DELETE SET NULL,
    page_number INTEGER,
    figure_index INTEGER,
    caption TEXT,
    image_path TEXT,
    image_url TEXT,
    figure_type VARCHAR(50),  -- chart, diagram, photo, schematic, etc.
    context_before TEXT,
    context_after TEXT,
    extraction_confidence FLOAT,
    metadata JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_figures_paper_id ON research.figures(paper_id);
CREATE INDEX IF NOT EXISTS idx_figures_chunk_id ON research.figures(chunk_id);
CREATE INDEX IF NOT EXISTS idx_figures_caption_trgm ON research.figures USING GIN (caption gin_trgm_ops);

-- Citations between papers
CREATE TABLE IF NOT EXISTS research.citations (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    citing_paper_id UUID NOT NULL REFERENCES research.papers(id) ON DELETE CASCADE,
    cited_paper_id UUID NOT NULL REFERENCES research.papers(id) ON DELETE CASCADE,
    citation_context TEXT,
    citation_type VARCHAR(50),  -- background, method, comparison, etc.
    citation_marker VARCHAR(20),  -- [1], [Smith2023], etc.
    chunk_id UUID REFERENCES research.paper_chunks(id) ON DELETE SET NULL,
    confidence FLOAT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(citing_paper_id, cited_paper_id, citation_marker)
);

CREATE INDEX IF NOT EXISTS idx_citations_citing ON research.citations(citing_paper_id);
CREATE INDEX IF NOT EXISTS idx_citations_cited ON research.citations(cited_paper_id);
CREATE INDEX IF NOT EXISTS idx_citations_context_trgm ON research.citations USING GIN (citation_context gin_trgm_ops);

-- ============================================
-- JOB MANAGEMENT (research schema)
-- ============================================

CREATE TYPE research.job_status AS ENUM (
    'pending',
    'running',
    'completed',
    'failed',
    'cancelled'
);

CREATE TABLE IF NOT EXISTS research.jobs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    question TEXT NOT NULL,
    context JSONB NOT NULL DEFAULT '{}',
    depth VARCHAR(20) DEFAULT 'standard',  -- quick, standard, deep
    status research.job_status NOT NULL DEFAULT 'pending',
    progress FLOAT DEFAULT 0.0,
    current_step VARCHAR(200),
    plan JSONB,
    sub_tasks JSONB NOT NULL DEFAULT '[]',
    retrieved_docs JSONB NOT NULL DEFAULT '[]',
    extracted_info JSONB NOT NULL DEFAULT '[]',
    synthesis TEXT,
    critique JSONB,
    quality_score FLOAT,
    gaps JSONB NOT NULL DEFAULT '[]',
    suggestions JSONB NOT NULL DEFAULT '[]',
    revision_count INTEGER DEFAULT 0,
    final_report TEXT,
    citations JSONB NOT NULL DEFAULT '[]',
    metadata JSONB NOT NULL DEFAULT '{}',
    error TEXT,
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_jobs_status ON research.jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON research.jobs(created_at);
CREATE INDEX IF NOT EXISTS idx_jobs_question_trgm ON research.jobs USING GIN (question gin_trgm_ops);

-- Job events for streaming/progress
CREATE TABLE IF NOT EXISTS research.job_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_id UUID NOT NULL REFERENCES research.jobs(id) ON DELETE CASCADE,
    event_type VARCHAR(50) NOT NULL,  -- progress, log, error, complete
    message TEXT,
    data JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_job_events_job_id ON research.job_events(job_id);
CREATE INDEX IF NOT EXISTS idx_job_events_created_at ON research.job_events(created_at);

-- ============================================
-- FEEDBACK (research schema)
-- ============================================

CREATE TABLE IF NOT EXISTS research.feedback (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    job_id UUID NOT NULL REFERENCES research.jobs(id) ON DELETE CASCADE,
    rating INTEGER NOT NULL CHECK (rating >= 1 AND rating <= 5),
    citation_accuracy INTEGER CHECK (citation_accuracy >= 1 AND citation_accuracy <= 5),
    completeness INTEGER CHECK (completeness >= 1 AND completeness <= 5),
    clarity INTEGER CHECK (clarity >= 1 AND clarity <= 5),
    usefulness INTEGER CHECK (usefulness >= 1 AND usefulness <= 5),
    comments TEXT,
    user_id VARCHAR(100),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_job_id ON research.feedback(job_id);
CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON research.feedback(created_at);

-- ============================================
-- INGESTION TRACKING (ingestion schema)
-- ============================================

CREATE TABLE IF NOT EXISTS ingestion.ingestion_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    source VARCHAR(50) NOT NULL,
    identifier VARCHAR(200) NOT NULL,  -- arxiv_id, pmid, patent_id, url, file_path
    status VARCHAR(20) NOT NULL,  -- pending, running, completed, failed
    paper_id UUID REFERENCES research.papers(id),
    chunks_created INTEGER DEFAULT 0,
    tables_extracted INTEGER DEFAULT 0,
    figures_extracted INTEGER DEFAULT 0,
    error TEXT,
    metadata JSONB NOT NULL DEFAULT '{}',
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(source, identifier)
);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_source ON ingestion.ingestion_runs(source);
CREATE INDEX IF NOT EXISTS idx_ingestion_runs_status ON ingestion.ingestion_runs(status);
CREATE INDEX IF NOT EXISTS idx_ingestion_runs_created_at ON ingestion.ingestion_runs(created_at);

-- ============================================
-- EVALUATION (evaluation schema)
-- ============================================

CREATE TABLE IF NOT EXISTS evaluation.eval_runs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    version VARCHAR(50) NOT NULL,
    dataset_name VARCHAR(100) NOT NULL,
    dataset_size INTEGER NOT NULL,
    metrics JSONB NOT NULL,
    thresholds JSONB NOT NULL,
    passed BOOLEAN NOT NULL,
    details JSONB,
    started_at TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_version ON evaluation.eval_runs(version);
CREATE INDEX IF NOT EXISTS idx_eval_runs_created_at ON evaluation.eval_runs(created_at);

CREATE TABLE IF NOT EXISTS evaluation.eval_samples (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    eval_run_id UUID NOT NULL REFERENCES evaluation.eval_runs(id) ON DELETE CASCADE,
    question_id VARCHAR(100) NOT NULL,
    question TEXT NOT NULL,
    expected_answer TEXT,
    expected_citations JSONB,
    expected_steps JSONB,
    actual_answer TEXT,
    actual_citations JSONB,
    metrics JSONB NOT NULL,
    passed BOOLEAN NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_eval_samples_eval_run_id ON evaluation.eval_samples(eval_run_id);
CREATE INDEX IF NOT EXISTS idx_eval_samples_question_id ON evaluation.eval_samples(question_id);

-- ============================================
-- UPDATED_AT TRIGGERS
-- ============================================

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ language 'plpgsql';

CREATE TRIGGER update_papers_updated_at BEFORE UPDATE ON research.papers
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_jobs_updated_at BEFORE UPDATE ON research.jobs
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ============================================
-- VIEWS FOR COMMON QUERIES
-- ============================================

-- Paper with chunk count
CREATE OR REPLACE VIEW research.papers_with_stats AS
SELECT
    p.*,
    COUNT(DISTINCT c.id) as chunk_count,
    COUNT(DISTINCT t.id) as table_count,
    COUNT(DISTINCT f.id) as figure_count,
    COUNT(DISTINCT cit.cited_paper_id) as references_count,
    COUNT(DISTINCT cit2.citing_paper_id) as cited_by_count
FROM research.papers p
LEFT JOIN research.paper_chunks c ON c.paper_id = p.id
LEFT JOIN research.tables t ON t.paper_id = p.id
LEFT JOIN research.figures f ON f.paper_id = p.id
LEFT JOIN research.citations cit ON cit.citing_paper_id = p.id
LEFT JOIN research.citations cit2 ON cit2.cited_paper_id = p.id
GROUP BY p.id;

-- Job progress summary
CREATE OR REPLACE VIEW research.jobs_summary AS
SELECT
    j.id,
    j.question,
    j.status,
    j.progress,
    j.current_step,
    j.quality_score,
    j.revision_count,
    j.created_at,
    j.started_at,
    j.completed_at,
    EXTRACT(EPOCH FROM (j.completed_at - j.started_at)) as duration_seconds
FROM research.jobs j;

-- ============================================
-- GRANTS (adjust for your roles)
-- ============================================

-- GRANT USAGE ON SCHEMA research TO app_user;
-- GRANT USAGE ON SCHEMA ingestion TO app_user;
-- GRANT USAGE ON SCHEMA evaluation TO app_user;
-- GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA research TO app_user;
-- GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA ingestion TO app_user;
-- GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA evaluation TO app_user;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA research TO app_user;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA ingestion TO app_user;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA evaluation TO app_user;

-- ============================================
-- PARTITIONING FOR LARGE TABLES (optional, for scale)
-- ============================================

-- Example: Partition paper_chunks by paper_id hash (for 10M+ chunks)
-- ALTER TABLE research.paper_chunks
--     PARTITION BY HASH (paper_id);
--
-- CREATE TABLE research.paper_chunks_p0 PARTITION OF research.paper_chunks FOR VALUES WITH (MODULUS 10, REMAINDER 0);
-- CREATE TABLE research.paper_chunks_p1 PARTITION OF research.paper_chunks FOR VALUES WITH (MODULUS 10, REMAINDER 1);
-- ... etc for p2-p9

-- Example: Partition job_events by time (for high-volume streaming)
-- ALTER TABLE research.job_events
--     PARTITION BY RANGE (created_at);
--
-- CREATE TABLE research.job_events_2024_01 PARTITION OF research.job_events
--     FOR VALUES FROM ('2024-01-01') TO ('2024-02-01');
-- ... etc monthly