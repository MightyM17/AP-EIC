EIC Assist - Rich email context V2

Requires the earlier paper_workflow_update already installed. Extract this
ZIP into your AP folder and run:
  python apply_rich_email_update.py --check
  python apply_rich_email_update.py
  streamlit run unified_journal_app_latest.py

The updater checks the existing integration points, compiles both files, and
creates a timestamped backup. It updates paper_first_email_assistant.py and
appends email-only definitions to your existing journal_paper_workflow.py.
It does NOT replace your navigation functions, change any chart, regenerate
papers or send any message. Do not run the old workflow updater again.

All 11 purposes and all 3 tones now use detailed, scenario-specific context.
Associate Editor emails include named reviewer status, dates, relevant
recommendations and optional report concerns. Reviewer emails include only
the recipient's own verified assignment information and anonymous counts.
Prospective reviewers receive a tailored invitation based on the recorded
reviewer profile, without other reviewers' identities or reports. Missing
or future events are omitted. Local fallback works without API credits.
AI output limit increases to 1800 tokens where the old 1200 cap is present.
The draft generation mode states when the AI omitted details and the richer
local draft was substituted. Short acknowledgements remain appropriately
brief. All drafts are editable and unsent.

Run python test_rich_email.py to reproduce the 33 synthetic purpose/tone
checks and additional edge cases. The full Streamlit app and live API have
not been exercised on your current local files. If --check fails, upload
your current paper_first_email_assistant.py and journal_paper_workflow.py.

Undo: restore the two original files from the backup_rich_email_* folder.
