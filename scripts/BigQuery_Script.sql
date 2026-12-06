WITH monthly_commit_counts AS (
  SELECT
    EXTRACT(YEAR FROM created_at) AS year,
    EXTRACT(MONTH FROM created_at) AS month,
    actor.login AS username,
    COUNT(*) AS push_count
  FROM
    `githubarchive.month.2026*`
  WHERE
    type = 'PushEvent'
    AND actor.login IS NOT NULL
    AND NOT REGEXP_CONTAINS(LOWER(actor.login), r'(\[bot\]|bot$)')
  GROUP BY
    year,
    month,
    username
),
ranked AS (
  SELECT
    year,
    month,
    username,
    push_count,
    ROW_NUMBER() OVER (
      PARTITION BY year, month
      ORDER BY push_count DESC, username ASC
    ) AS rank_in_month
  FROM
    monthly_commit_counts
)
SELECT
  year,
  month,
  rank_in_month,
  username,
  push_count
FROM
  ranked
WHERE
  rank_in_month <= 1000
ORDER BY
  year,
  month,
  rank_in_month;