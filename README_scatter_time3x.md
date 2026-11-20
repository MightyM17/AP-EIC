# Reviewer Efficiency + Paper Turnaround Scatter + 3× Journal Timelines

This patch is for your existing `unified_journal_app_latest.py` or `unified_journal_app.py`. It does **not** replace the entire app.

## Setup (macOS)

Copy `journal_scatter_time3x.py` and `apply_review_scatter_patch.py` into the same folder as your Streamlit app, for example:

`/Users/Param/Desktop/SBU/AP/`

From Terminal:

```bash
cd "/Users/Param/Desktop/SBU/AP"
pip install -U streamlit plotly pandas numpy
python apply_review_scatter_patch.py "unified_journal_app_latest.py"
streamlit run "unified_journal_app_latest.py"
```

If your main file has a different name, change `unified_journal_app_latest.py` in the commands accordingly.

The patcher creates a source-code backup called `<your app>.before_scatter3x.py`. It also backs up the existing `Unified_Journal` directory to `Unified_Journal_backup_before_scatter3x` before any automatic rebuild. You should keep that backup if you've customized generated tables.

## Results

- **Reviewer POV:** reviewer efficiency scatter. X = completed reviews, Y = average days from invitation acceptance to review submission. **Bottom-right = few reviews and slow turnaround.** Clicking a dot opens reviewer details and provides a button to open Reviewer POV.
- **Journal Overview:** paper scatter. X = reviews submitted by the simulation snapshot, Y = elapsed submission time for active papers or final letter turnaround for resolved papers. **Bottom-right = few reviews and long elapsed time.** Clicking a dot shows the paper, its reviewer assignments, submitted scores, and recommended action. A button takes you to Paper POV.
- **Timeline stretching:** all simulated event dates and due dates are transformed as `new_date = reference_date + 3 × (old_date − reference_date)` around the simulation's reference date (default 15 October 2026). Consequently, all differences between dated events are three times as large, **but every event remains on the same side of the reference date**, so the reference snapshot's stage mix remains unchanged. Review content, reviewer personas, scores and decision labels do not change.

The app automatically rebuilds its generated tables on the next run if it uses the existing build-version check; otherwise click **Rebuild unified journal** once in the sidebar.

## Important notes

- These are **simulated** event dates, not dates from the actual manuscripts or scientific reviews.
- The plot of reviewer time requires both an accepted-date and submitted-date. Reviewers with no completed, dated assignment are omitted rather than assigned a fake average.
- Active-paper Y values measure current age; resolved-paper Y values measure final turnaround. The tooltip identifies which basis is being used.
- If your file differs materially from the unified app discussed here, the patcher will stop without altering it and report which anchor was missing. Upload the current app file to get a tailored patch.
- Do not call `stretch_journal_frames` a second time on saved CSVs. Its proper location is **once inside the journal-building function after retiming**, before writing the generated CSVs. The patcher inserts it there.
