"""Safely install the 3x timeline + clickable scatter views in unified_journal_app*.py.

Run from the directory containing this script and journal_scatter_time3x.py:

  python apply_review_scatter_patch.py "/Users/Param/Desktop/SBU/AP/unified_journal_app_latest.py"

Creates a dated-independent .before_scatter3x.py backup; re-running is safe.
Does not delete or overwrite your Unified_Journal CSVs.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

IMPORT_BLOCK = '''from journal_scatter_time3x import (
    stretch_journal_frames,
    render_review_turnaround_scatter,
    render_reviewer_efficiency_scatter,
)
'''

BUILDER_BLOCK = '''    # Stretch ALL timeline events together around the common snapshot date.
    # The stage mix at SIMULATION_REFERENCE_DATE stays the same.
    papers, assignments, unified_reviews = stretch_journal_frames(
        papers, assignments, unified_reviews,
        reference_date=SIMULATION_REFERENCE_DATE,
        factor=3.0,
    )

'''

JOURNAL_CHART_BLOCK = '''    render_review_turnaround_scatter(
        papers=paper_state,
        assignments=assignment_state,
        reviews=reviews,
        snapshot=snapshot,
        recommendations=recs,
    )

'''

REVIEWER_CHART_BLOCK = '''    render_reviewer_efficiency_scatter(
        reviewers=reviewers,
        assignments=assignment_state,
        snapshot=snapshot,
    )

'''


def patch_app(app_path: Path):
    app_path = Path(app_path).expanduser().resolve()
    module_file = Path(__file__).with_name("journal_scatter_time3x.py")
    if not app_path.is_file():
        raise FileNotFoundError(f"Cannot find app: {app_path}")
    if not module_file.is_file():
        raise FileNotFoundError(f"Keep journal_scatter_time3x.py beside this patcher: {module_file}")
    if app_path.parent != module_file.parent:
        shutil.copy2(module_file, app_path.parent / module_file.name)
        print(f"Copied helper to {app_path.parent / module_file.name}")

    original = app_path.read_text(encoding="utf-8")
    src = original
    changes = []

    if "from journal_scatter_time3x import" not in src:
        future = re.search(r"(?m)^from __future__ import annotations\s*\n", src)
        if future:
            src = src[:future.end()] + "\n" + IMPORT_BLOCK + "\n" + src[future.end():]
        else:
            src = IMPORT_BLOCK + "\n" + src
        changes.append("added helper imports")

    if "papers, assignments, unified_reviews = stretch_journal_frames(" not in src:
        # The original v2 builder returns four frames from retime_journal.
        retime_pattern = re.compile(
            r"(?m)^    papers, assignments, unified_reviews, scenario_catalog\s*=\s*"
            r"retime_journal_for_active_snapshot\(\s*\n"
            r"(?:[^\n]*\n){1,14}?"
            r"    \)\s*\n"
        )
        match = retime_pattern.search(src)
        if match:
            src = src[:match.end()] + "\n" + BUILDER_BLOCK + src[match.end():]
        elif "    # Reviewer summary stats." in src:
            anchor = "    # Reviewer summary stats."
            src = src.replace(anchor, BUILDER_BLOCK + anchor, 1)
        else:
            raise RuntimeError(
                "Couldn't find the original scenario retiming step in your app. "
                "No file was changed. Please add the builder hook manually or upload your app file."
            )
        changes.append("added 3x stretch AFTER scenario timing and BEFORE the table save")

    if "render_review_turnaround_scatter(\n        papers=paper_state" not in src:
        overview_start = src.find('if selected_tab == "Journal Overview":')
        if overview_start < 0:
            raise RuntimeError("Could not find the Journal Overview section. No file was changed.")
        overview_end = src.find('if selected_tab == "Paper POV":', overview_start)
        if overview_end < 0:
            overview_end = len(src)
        head = src[:overview_start]
        section = src[overview_start:overview_end]
        tail = src[overview_end:]
        marker = '    st.subheader("Highest-priority manuscripts")'
        if marker in section:
            section = section.replace(marker, JOURNAL_CHART_BLOCK + marker, 1)
        else:
            # Append near end of section, but retain the next section's comments.
            section += "\n" + JOURNAL_CHART_BLOCK
        src = head + section + tail
        changes.append("added clickable paper scatter to Journal Overview")

    if "render_reviewer_efficiency_scatter(\n        reviewers=reviewers" not in src:
        reviewer_start = src.find('if selected_tab == "Reviewer POV":')
        if reviewer_start < 0:
            raise RuntimeError("Could not find the Reviewer POV section. No file was changed.")
        reviewer_end = src.find('\nif selected_tab == "AE POV":', reviewer_start)
        if reviewer_end < 0:
            reviewer_end = src.find('\nif selected_tab == "AP / AE POV":', reviewer_start)
        if reviewer_end < 0:
            raise RuntimeError("Could not find end of Reviewer POV. No file was changed.")
        head = src[:reviewer_start]
        section = src[reviewer_start:reviewer_end]
        tail = src[reviewer_end:]
        # The section starts with st.subheader; add chart immediately after.
        subhead = re.search(r'(?m)^    st\.subheader\("Reviewer POV"\)\s*\n', section)
        if subhead:
            section = section[:subhead.end()] + "\n" + REVIEWER_CHART_BLOCK + section[subhead.end():]
        else:
            section = section.replace('if selected_tab == "Reviewer POV":\n',
                                      'if selected_tab == "Reviewer POV":\n' + REVIEWER_CHART_BLOCK, 1)
        src = head + section + tail
        changes.append("added clickable reviewer efficiency scatter to Reviewer POV")

    # Trigger automatic source-table rebuild if the existing app supports
    # app build version checking. Otherwise the user can click the sidebar's
    # Rebuild unified journal button once.
    version_match = re.search(r'(?m)^BUILD_VERSION\s*=\s*["\']([^"\']+)["\']', src)
    if version_match and version_match.group(1) != "3.0-review-scatter":
        src = src[:version_match.start()] + 'BUILD_VERSION = "3.0-review-scatter"' + src[version_match.end():]
        changes.append("bumped build version to rebuild journal data once")
    elif not version_match:
        print("NOTE: App has no BUILD_VERSION check. Click 'Rebuild unified journal' once after launching.")

    if not changes:
        print("Already patched; no changes made.")
        return
    compile(src, str(app_path), "exec")
    backup = app_path.with_name(app_path.stem + ".before_scatter3x.py")
    if not backup.exists():
        backup.write_text(original, encoding="utf-8")
    # The updated build version can regenerate Unified_Journal tables at startup.
    # Preserve all existing CSVs and editable communication drafts first.
    unified = app_path.parent / "Unified_Journal"
    unified_backup = app_path.parent / "Unified_Journal_backup_before_scatter3x"
    if unified.is_dir() and not unified_backup.exists():
        shutil.copytree(unified, unified_backup)
        print(f"Backed up unified journal: {unified_backup}")
    app_path.write_text(src, encoding="utf-8")
    print(f"Updated: {app_path}")
    print(f"Backup: {backup}")
    for change in changes:
        print(f"  - {change}")
    print("Run: streamlit run '" + str(app_path) + "'")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: python apply_review_scatter_patch.py "/path/to/unified_journal_app_latest.py"')
        sys.exit(2)
    try:
        patch_app(Path(sys.argv[1]))
    except Exception as exc:
        print(f"PATCH FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
