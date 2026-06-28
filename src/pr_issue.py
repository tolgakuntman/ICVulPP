import re
import sqlite3
import pandas as pd
from pathlib import Path

# ----------------------------
# Config — script-location relative, OS-independent.
# ----------------------------
_DATA = Path(__file__).resolve().parents[1] / "DATA_FINAL"
PR_CSV    = _DATA / "sdlc_filtered" / "pull_request_info_v4.csv"
ISSUE_CSV = _DATA / "sdlc_filtered" / "issue_info_v4.csv"
SQLITE_DB = _DATA / "sdlc_filtered" / "graph_links.sqlite"
CHUNKSIZE_ISSUE = 200_000
CHUNKSIZE_PR = 100_000

FALLBACK_CONFIDENCE = 0.6  # shared_commit_context

# Regex for closing keywords in PR title
CLOSING_RE = re.compile(r'(?i)\b(fixes|closes|resolves)\b\s*[:\-]?\s*#(\d+)\b')

# Minimal columns (reduce memory)
ISSUE_COLS = [
    "issue_id", "repository_url", "fc_hash", "vcc_hash",
    "window_since", "window_until"
]
PR_COLS = [
    "pr_id", "repository_url", "fc_hash", "vcc_hash",
    "window_since", "window_until", "title"
]

# Parse these columns as datetimes
DT_COLS = ["window_since", "window_until"]

# Force string dtype for ids/hashes/urls to avoid mixed types
STR_DTYPE = {
    "issue_id": "string",
    "pr_id": "string",
    "repository_url": "string",
    "fc_hash": "string",
    "vcc_hash": "string",
    "title": "string",
}

def to_dt(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce", utc=True)

def na_to_none(x):
    # Converts pd.NA / NaN to None so sqlite can bind it
    return None if pd.isna(x) else x

# Convert pandas Timestamp to ISO string or None for SQLite
def dt_to_iso(x):
    if pd.isna(x):
        return None
    # ensure string for SQLite comparisons
    return pd.Timestamp(x).isoformat()

# Overlap condition with open-ended window_until:
# pr.window_since <= issue.window_until(or infinity) AND issue.window_since <= pr.window_until(or infinity)
# We'll implement in SQL using COALESCE(window_until, '9999-12-31T23:59:59+00:00')
INF = "9999-12-31T23:59:59+00:00"

# ----------------------------
# 1) Build SQLite DB + load issues in batches
# ----------------------------
if SQLITE_DB.exists():
    SQLITE_DB.unlink()

con = sqlite3.connect(SQLITE_DB.as_posix())
cur = con.cursor()

cur.executescript("""
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

DROP TABLE IF EXISTS issue_min;
CREATE TABLE issue_min (
  issue_id        TEXT NOT NULL,
  repository_url  TEXT NOT NULL,
  fc_hash         TEXT,
  vcc_hash        TEXT,
  window_since    TEXT,  -- ISO timestamp
  window_until    TEXT   -- ISO timestamp or NULL (open ended)
);

DROP TABLE IF EXISTS pr_issue;
CREATE TABLE pr_issue (
  pr_id          TEXT NOT NULL,
  issue_id       TEXT NOT NULL,
  repository_url TEXT NOT NULL,
  window_since   TEXT,
  window_until   TEXT,
  link_method    TEXT NOT NULL,
  confidence     REAL NOT NULL,
  PRIMARY KEY (pr_id, issue_id, repository_url)
);
""")
con.commit()

# Load issue CSV in chunks
issue_reader = pd.read_csv(
    ISSUE_CSV,
    usecols=ISSUE_COLS,
    dtype={k: STR_DTYPE.get(k, "string") for k in ISSUE_COLS},
    chunksize=CHUNKSIZE_ISSUE,
)

print("Loading issues into SQLite (batched)...")
for i, chunk in enumerate(issue_reader, start=1):
    
    for c in ["fc_hash", "vcc_hash"]:
        if c in chunk.columns:
            chunk[c] = chunk[c].astype("string")

    # normalize datetimes
    chunk["window_since"] = to_dt(chunk["window_since"])
    chunk["window_until"] = to_dt(chunk["window_until"])
    # to ISO strings for SQLite
    chunk["window_since"] = chunk["window_since"].map(dt_to_iso)
    chunk["window_until"] = chunk["window_until"].map(dt_to_iso)

    # Insert rows
    cols = ["issue_id", "repository_url", "fc_hash", "vcc_hash", "window_since", "window_until"]
    rows = []
    for t in chunk[cols].itertuples(index=False, name=None):
        rows.append(tuple(na_to_none(v) for v in t))

    cur.executemany(
        "INSERT INTO issue_min (issue_id, repository_url, fc_hash, vcc_hash, window_since, window_until) VALUES (?, ?, ?, ?, ?, ?)",
        rows
    )
    con.commit()
    if i % 5 == 0:
        print(f"  - inserted ~{i*CHUNKSIZE_ISSUE:,} issue rows (so far)")

print("Creating indexes on issue_min...")
cur.executescript("""
CREATE INDEX IF NOT EXISTS idx_issue_repo_id ON issue_min(repository_url, issue_id);
CREATE INDEX IF NOT EXISTS idx_issue_repo_ctx ON issue_min(repository_url, fc_hash, vcc_hash);
CREATE INDEX IF NOT EXISTS idx_issue_windows ON issue_min(repository_url, window_since, window_until);
""")
con.commit()

# ----------------------------
# 2) Helpers: upsert links into pr_issue (keeps best confidence)
# ----------------------------
def upsert_links(link_rows):
    """
    link_rows: iterable of tuples:
      (pr_id, issue_id, repository_url, window_since, window_until, link_method, confidence)
    """
    cur.executemany("""
    INSERT INTO pr_issue (pr_id, issue_id, repository_url, window_since, window_until, link_method, confidence)
    VALUES (?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(pr_id, issue_id, repository_url) DO UPDATE SET
      window_since = CASE
        WHEN excluded.confidence > pr_issue.confidence THEN excluded.window_since
        ELSE pr_issue.window_since
      END,
      window_until = CASE
        WHEN excluded.confidence > pr_issue.confidence THEN excluded.window_until
        ELSE pr_issue.window_until
      END,
      link_method = CASE
        WHEN excluded.confidence > pr_issue.confidence THEN excluded.link_method
        ELSE pr_issue.link_method
      END,
      confidence = CASE
        WHEN excluded.confidence > pr_issue.confidence THEN excluded.confidence
        ELSE pr_issue.confidence
      END;
    """, link_rows)
def stream_upsert_from_query(sql: str, batch_size: int = 50_000):
    """
    Execute a SELECT query and upsert results into pr_issue in batches,
    avoiding fetchall() memory blowups.
    """
    cur.execute(sql)
    while True:
        rows = cur.fetchmany(batch_size)
        if not rows:
            break
        upsert_links(rows)

# ----------------------------
# 3) Stream PRs in chunks and generate links
# ----------------------------
print("Processing PRs (batched) and generating pr_issue links...")

pr_reader = pd.read_csv(
    PR_CSV,
    usecols=PR_COLS,
    dtype={k: STR_DTYPE.get(k, "string") for k in PR_COLS},
    chunksize=CHUNKSIZE_PR,
)

total_pr = 0
total_insert_attempts = 0

for b, pr_chunk in enumerate(pr_reader, start=1):
    total_pr += len(pr_chunk)

    # normalize datetimes
    pr_chunk["window_since"] = to_dt(pr_chunk["window_since"])
    pr_chunk["window_until"] = to_dt(pr_chunk["window_until"])

    # Convert to ISO for SQLite joins
    pr_chunk["pr_ws"] = pr_chunk["window_since"].map(dt_to_iso)
    pr_chunk["pr_wu"] = pr_chunk["window_until"].map(dt_to_iso)

    # --- A) closing_keyword links
    # Extract all referenced issue numbers per PR title (many-to-many)
    # We'll build a small temp table of (pr_id, repository_url, pr_ws, pr_wu, issue_id_ref)
    refs = []
    # using vectorized-ish approach: iterate rows but only over the chunk (bounded)
    for pr_id, repo, pr_ws, pr_wu, title in pr_chunk[["pr_id","repository_url","pr_ws","pr_wu","title"]].itertuples(index=False, name=None):
        if pd.isna(title):
            continue
        title_str = str(title)
        for m in CLOSING_RE.finditer(title_str):
            issue_ref = m.group(2)
            refs.append((pr_id, repo, pr_ws, pr_wu, issue_ref))

    if refs:
        cur.execute("DROP TABLE IF EXISTS tmp_pr_refs;")
        cur.execute("""
        CREATE TEMP TABLE tmp_pr_refs (
          pr_id TEXT,
          repository_url TEXT,
          pr_ws TEXT,
          pr_wu TEXT,
          issue_ref TEXT
        );
        """)
        cur.executemany(
            "INSERT INTO tmp_pr_refs (pr_id, repository_url, pr_ws, pr_wu, issue_ref) VALUES (?, ?, ?, ?, ?)",
            refs
        )

        # Join with issue_min + enforce overlapping windows + compute intersection window
        sql_keyword = f"""
        SELECT
          r.pr_id,
          i.issue_id,
          r.repository_url,
          CASE
            WHEN r.pr_ws IS NULL THEN i.window_since
            WHEN i.window_since IS NULL THEN r.pr_ws
            WHEN r.pr_ws > i.window_since THEN r.pr_ws ELSE i.window_since
          END AS link_ws,
          CASE
            WHEN COALESCE(r.pr_wu, '{INF}') < COALESCE(i.window_until, '{INF}') THEN r.pr_wu
            ELSE i.window_until
          END AS link_wu,
          'closing_keyword' AS link_method,
          1.0 AS confidence
        FROM tmp_pr_refs r
        JOIN issue_min i
          ON i.repository_url = r.repository_url
        AND i.issue_id = r.issue_ref
        WHERE COALESCE(r.pr_ws, '') <= COALESCE(i.window_until, '{INF}')
          AND COALESCE(i.window_since, '') <= COALESCE(r.pr_wu, '{INF}')
        """

        # stream instead of fetchall
        before = cur.execute("SELECT COUNT(*) FROM pr_issue").fetchone()[0]
        stream_upsert_from_query(sql_keyword, batch_size=50_000)
        after = cur.execute("SELECT COUNT(*) FROM pr_issue").fetchone()[0]
        total_insert_attempts += (after - before)


    # --- B) shared_commit_context fallback links
    # Load the PR chunk into a temp table and join in SQLite
    cur.execute("DROP TABLE IF EXISTS tmp_pr_chunk;")
    cur.execute("""
    CREATE TEMP TABLE tmp_pr_chunk (
      pr_id TEXT,
      repository_url TEXT,
      fc_hash TEXT,
      vcc_hash TEXT,
      pr_ws TEXT,
      pr_wu TEXT
    );
    """)
    
    cols = ["pr_id","repository_url","fc_hash","vcc_hash","pr_ws","pr_wu"]
    pr_rows = []
    for t in pr_chunk[cols].itertuples(index=False, name=None):
        pr_rows.append(tuple(na_to_none(v) for v in t))

    cur.executemany(
        "INSERT INTO tmp_pr_chunk (pr_id, repository_url, fc_hash, vcc_hash, pr_ws, pr_wu) VALUES (?, ?, ?, ?, ?, ?)",
        pr_rows
    )

    sql_fallback = f"""
    SELECT
      p.pr_id,
      i.issue_id,
      p.repository_url,
      CASE
        WHEN p.pr_ws IS NULL THEN i.window_since
        WHEN i.window_since IS NULL THEN p.pr_ws
        WHEN p.pr_ws > i.window_since THEN p.pr_ws ELSE i.window_since
      END AS link_ws,
      CASE
        WHEN COALESCE(p.pr_wu, '{INF}') < COALESCE(i.window_until, '{INF}') THEN p.pr_wu
        ELSE i.window_until
      END AS link_wu,
      'shared_commit_context' AS link_method,
      {FALLBACK_CONFIDENCE} AS confidence
    FROM tmp_pr_chunk p
    JOIN issue_min i
      ON i.repository_url = p.repository_url
    AND i.fc_hash = p.fc_hash
    AND i.vcc_hash = p.vcc_hash
    WHERE COALESCE(p.pr_ws, '') <= COALESCE(i.window_until, '{INF}')
      AND COALESCE(i.window_since, '') <= COALESCE(p.pr_wu, '{INF}')
    """

    # stream instead of fetchall
    before = cur.execute("SELECT COUNT(*) FROM pr_issue").fetchone()[0]
    stream_upsert_from_query(sql_fallback, batch_size=50_000)
    after = cur.execute("SELECT COUNT(*) FROM pr_issue").fetchone()[0]
    total_insert_attempts += (after - before)


    con.commit()

    if b % 5 == 0:
        n_links = cur.execute("SELECT COUNT(*) FROM pr_issue").fetchone()[0]
        print(f"  - processed PRs: {total_pr:,} | current pr_issue rows: {n_links:,} | attempted inserts so far: {total_insert_attempts:,}")

print("Done. Final link count:", cur.execute("SELECT COUNT(*) FROM pr_issue").fetchone()[0])

# ----------------------------
# 4) Export pr_issue to CSV
# ----------------------------
OUT_CSV = _DATA / "sdlc_filtered" / "pr_issue.csv"
print("Exporting pr_issue to:", OUT_CSV)

# Stream export in chunks to avoid large memory use
with open(OUT_CSV, "w", encoding="utf-8") as f:
    f.write("pr_id,issue_id,repository_url,window_since,window_until,link_method,confidence\n")
    offset = 0
    page = 200_000
    while True:
        rows = cur.execute(f"""
        SELECT pr_id, issue_id, repository_url, window_since, window_until, link_method, confidence
        FROM pr_issue
        LIMIT {page} OFFSET {offset}
        """).fetchall()
        if not rows:
            break
        for r in rows:
            # basic csv escaping for commas in repository_url is unlikely but handle minimal quoting
            pr_id, issue_id, repo, ws, wu, method, conf = r
            def q(x):
                if x is None:
                    return ""
                x = str(x)
                if "," in x or '"' in x:
                    x = '"' + x.replace('"', '""') + '"'
                return x
            line = ",".join([q(pr_id), q(issue_id), q(repo), q(ws), q(wu), q(method), str(conf)]) + "\n"
            f.write(line)
        offset += page

print("Export complete.")
con.close()
