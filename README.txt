PAPER WORKFLOW UPDATE - EIC Assist
================================

This package contains the complete updater and supporting Python module.
It modifies your existing three files in place (no downloading old app
versions, no dataset rebuild). The current repository structure was checked
before writing the patch.

1. Extract the ZIP into your AP project folder (same folder as
   unified_journal_app_latest.py, journal_scatter_time3x.py and
   paper_first_email_assistant.py).
2. In Terminal:
   cd "/Users/Param/Desktop/SBU/AP"
   python apply_paper_workflow_update.py --check
   python apply_paper_workflow_update.py
   streamlit run unified_journal_app_latest.py

If the updater is in another folder, give your project directory explicitly:
   python apply_paper_workflow_update.py "/Users/Param/Desktop/SBU/AP"

The --check option validates all expected code sections and compilation
without making changes. If your current local code differs from the
recognized structure, it stops before replacing any files. A timestamped
backup of all modified files is created automatically.

CHANGES
- Journal Overview: elapsed time on X, number of submitted reviews on Y.
  Both axes increase naturally. Existing square-root time spacing, exact
  hover values, jitter, filters and review-count rainbow are retained.
- Clicking a manuscript dot switches directly to Paper POV and selects
  that exact paper by ID; no intermediate button required.
- Communications now lives at the bottom of Paper POV, with the same
  manuscript automatically selected. No separate Communications nav tab.
  Full reviewer assignment history remains available for personalization
  and candidate workload calculations.
- AE emails contain individual reviewer IDs/names, statuses, due dates,
  overdue days and submitted dates where available. Reviewer-facing
  emails include their own assignment dates, reminders and history,
  without disclosing identities or reports from other reviewers.
- AI prompt permits longer messages and local draft generation also
  receives verified context. The draft-only editing/save workflow remains.
- Existing Messages.csv columns are preserved when saving new drafts.
- No changes to the recommendation model, reviewer POV charts, data
  generation or 3x timing logic.

Validation: checked repository integration anchors; compiled the updater,
helper and patched examples; tested simulated chart-click navigation,
axis direction, reviewer context, date validation, role-based confidentiality,
and draft CSV schema preservation. Full Streamlit end-to-end testing on
your current local app and dataset has not been performed.

If you need to undo the patch, restore the three files from the backup
folder. The added journal_paper_workflow.py can then be removed.
