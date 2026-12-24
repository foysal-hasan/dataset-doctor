"""Dataset doctor: uploaded datasets and the problems found in them."""

from alembic import op

revision = "dataset_doctor_01"
down_revision = "0001"

TABLES = ("dataset_doctor_datasets", "dataset_doctor_findings")


def upgrade() -> None:
    op.execute("""
    CREATE TABLE dataset_doctor_datasets (
        id uuid PRIMARY KEY DEFAULT uuidv7(),
        org_id uuid NOT NULL REFERENCES organizations ON DELETE CASCADE,
        name text NOT NULL,
        form text NOT NULL CHECK (form IN ('csv', 'jsonl')),
        content text,
        text_column text NOT NULL,
        label_column text NOT NULL,
        split_column text,
        threshold float8 NOT NULL,
        rows int NOT NULL,
        status text NOT NULL DEFAULT 'checking' CHECK (status IN ('checking', 'ready', 'failed')),
        error text,
        report jsonb,
        created_by text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now()
    );
    CREATE INDEX ON dataset_doctor_datasets (org_id, id DESC);
    CREATE TABLE dataset_doctor_findings (
        id uuid PRIMARY KEY DEFAULT uuidv7(),
        org_id uuid NOT NULL REFERENCES organizations ON DELETE CASCADE,
        dataset_id uuid NOT NULL REFERENCES dataset_doctor_datasets ON DELETE CASCADE,
        kind text NOT NULL,
        message text NOT NULL,
        rows int[] NOT NULL,
        dropped int[] NOT NULL,
        relabel jsonb NOT NULL,
        current_label text NOT NULL,
        suggested text NOT NULL,
        excerpts jsonb NOT NULL,
        accepted boolean NOT NULL,
        revision int NOT NULL DEFAULT 0,
        decided_by text,
        opinion_status text NOT NULL DEFAULT 'none' CHECK (opinion_status IN ('none', 'working', 'ready', 'failed')),
        opinion_run int NOT NULL DEFAULT 0,
        opinion jsonb,
        opinion_error text
    );
    CREATE INDEX ON dataset_doctor_findings (org_id, dataset_id, kind, id);
    CREATE INDEX ON dataset_doctor_findings (dataset_id, id);
    """)
    for table in TABLES:
        op.execute(f"""
        ALTER TABLE {table} ENABLE ROW LEVEL SECURITY;
        CREATE POLICY own_organization ON {table} TO app
            USING (org_id = nullif(current_setting('app.org_id', true), '')::uuid)
            WITH CHECK (org_id = nullif(current_setting('app.org_id', true), '')::uuid);
        """)


def downgrade() -> None:
    op.execute(f"DROP TABLE {', '.join(reversed(TABLES))}")
