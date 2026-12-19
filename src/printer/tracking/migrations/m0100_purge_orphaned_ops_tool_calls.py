"""Delete the ops monitor's tool calls whose run the 30-day ops cleanup removed.

The cleanup deleted old ops runs but not their tool calls, so every ops run
left its audit rows behind for good. It now deletes them with the run; this
clears the backlog. A rollback is safe: older code never reads these rows, it
only stops deleting new ones.

The orphaned run ids come from the run_id index, not a table scan: role sits
after result_text in the row, so filtering on it first walks every row's
overflow pages, far slower on a large table read cold.
"""

from printer.tracking.migrations import Migration

migration = Migration(
    version=100,
    description="Delete ops-monitor tool calls left behind by deleted ops runs",
    sql="""\
DELETE FROM tool_calls
WHERE role = 'ops_monitor' AND run_id IN (
    SELECT DISTINCT run_id FROM tool_calls
    WHERE run_id != '' AND run_id NOT IN (SELECT id FROM agent_runs)
);
""",
)
