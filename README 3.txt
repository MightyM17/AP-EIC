AE-only email refinement (requires Rich Email Context V2)

Extract the ZIP into your AP project folder. From that folder:
  python apply_concise_ae_update.py --check
  python apply_concise_ae_update.py
  streamlit run unified_journal_app_latest.py

The updater only appends AE-specific drafting and validation overrides to
journal_paper_workflow.py. It creates a timestamped backup and is idempotent.
No other files, email types, chart settings, navigation or datasets change.
AE AI prompts request 90-160 words and omit raw report text, scores, and
routine table fields. Named outstanding reviewers and relevant deadlines
remain. The local fallback uses the same focused approach. Complex cases
may require more words. No emails are sent.

Optional regression test (from the AP folder):
  python test_concise_ae.py

Manual installation if needed: append the entire contents of ae_email_override.py
at the end of journal_paper_workflow.py, only once and only after V2 is installed.
Do not replace your workflow module with the override file.

Tested on the previous V2 package with synthetic records, not on your local
Mac app or with a live AI call. If the compatibility check fails, upload your
current journal_paper_workflow.py.
