"""Unified Journal: clickable reviews-vs-turnaround scatter and 3x timeline scaling.

Usage in the unified journal builder, AFTER the scenario retiming step and BEFORE
saving Tables/Decisions:

    papers, assignments, unified_reviews = stretch_journal_frames(
        papers, assignments, unified_reviews,
        reference_date=SIMULATION_REFERENCE_DATE,
        factor=3.0,
    )

Usage inside `if selected_tab == "Journal Overview":`:

    render_review_turnaround_scatter(
        papers=paper_state,
        assignments=assignment_state,
        reviews=reviews,
        snapshot=snapshot,
        recommendations=recs,
    )

Requires: pandas, numpy, plotly, streamlit (for chart rendering only).
No changes to manuscript content, reviewer personas, scores, or decisions.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px


# Shared ordered palette, matching the Journal Overview scatterplot.
REVIEW_RAINBOW = [
    [0.00, "#EF4444"],  # red
    [0.25, "#F59E0B"],  # orange
    [0.50, "#EAB308"],  # yellow
    [0.75, "#22C55E"],  # green
    [1.00, "#3B82F6"],  # blue
]

REVIEW_DECISION_COLORS = {
    "Reject": "#EF4444",
    "Major Revision": "#F59E0B",
    "Minor Revision": "#22C55E",
    "Accept": "#3B82F6",
    "Unknown": "#9CA3AF",
}


def review_scoring_history_figure(reviews: pd.DataFrame):
    """Reviewer scoring history with consistent, ordered decision colors."""
    data = reviews.copy()
    data["Score"] = pd.to_numeric(data["Score"], errors="coerce")
    data["Decision"] = data["Decision"].fillna("Unknown").astype(str).str.strip()
    canonical = {key.casefold(): key for key in REVIEW_DECISION_COLORS}
    data["Decision"] = data["Decision"].map(lambda v: canonical.get(v.casefold(), "Unknown"))
    data = data.dropna(subset=["Score"]).copy()
    numeric_id = pd.to_numeric(data["PaperID"], errors="coerce")
    if numeric_id.notna().all():
        data["PaperID"] = numeric_id
    data = data.sort_values("PaperID")
    fig = px.scatter(
        data, x="PaperID", y="Score", color="Decision",
        hover_name="PaperTitle" if "PaperTitle" in data.columns else None,
        category_orders={"Decision": list(REVIEW_DECISION_COLORS)},
        color_discrete_map=REVIEW_DECISION_COLORS,
        labels={"PaperID": "Paper ID", "Score": "Review score", "Decision": "Recommendation"},
    )
    fig.update_traces(marker=dict(size=12, opacity=0.88,
                      line=dict(width=0.7, color="rgba(255,255,255,0.65)")))
    fig.update_xaxes(autorange=True, showgrid=True, gridcolor="rgba(140,140,140,0.18)")
    fig.update_yaxes(autorange=False, range=[0, 10], dtick=1,
                     showgrid=True, gridcolor="rgba(140,140,140,0.18)")
    fig.update_layout(height=450, hovermode="closest", legend=dict(orientation="h", y=1.05, x=0))
    return fig


# Scale only actual journal event datetimes. The reference date itself is not
# an event and must remain unchanged; neither content nor status labels change.
_EXCLUDE_DATE_COLS = {
    "SimulationReferenceDate", "SnapshotDate", "AsOfDate", "BuildDate",
    "DataGeneratedDate", "OriginalSourceDate",
}
_KNOWN_DATE_COLS = {
    "DatePaperSubmitted", "DateReviewersFullyAssigned", "DateFirstReviewReceived",
    "DateAllReviewsReceived", "ReviewPhaseClosedDateAtEnd", "AE_RecommendationDate",
    "EIC_DecisionDate", "DateDecisionLetterSent", "DateReviewerInvited",
    "DateInvitationAccepted", "DateInvitationResolved", "DateNoResponseCensor",
    "DateNoResponseTerminal", "DateReviewDue", "DateReviewSubmitted",
    "DateFirstReminderSent", "DateLastReminderSent",
    "ReviewerAssignmentTerminalDateAtEnd", "DateInvitationDeclined",
    "LastReminderDate", "DateLastReminder", "DateAssignedToAE",
    "DateAssignedToAssociateEditor", "AEAssignmentDate", "ReviewDueDate",
    "ReviewSubmittedAt", "ReviewDate", "DecisionLetterDate",
}
_DURATION_COLS = {
    "TotalTime_SubmissionToDecision_Days", "SubmissionToDecisionDays",
    "TotalTime_SubmissionToDecisionLetter_Days", "TotalTurnaroundDays",
}


def _event_date_cols(frame: pd.DataFrame):
    result = []
    for col in frame.columns:
        key = str(col)
        if key in _EXCLUDE_DATE_COLS:
            continue
        if key in _KNOWN_DATE_COLS:
            result.append(col)
            continue
        low = key.casefold()
        # Common event field conventions, excluding duration fields and text
        # containing 'date' incidentally (e.g. Candidate).
        if (
            low.startswith("date")
            or low.endswith("date")
            or low.endswith("timestamp")
            or low.endswith("_at")
            or low.endswith("submittedat")
        ) and not low.endswith("days") and not low.startswith("original"):
            result.append(col)
    return result


def stretch_frame_dates(frame: pd.DataFrame, reference_date, factor: float = 3.0) -> pd.DataFrame:
    """Affine-stretch event dates about a fixed snapshot reference.

    new_date = reference + factor * (old_date - reference).

    This leaves past events in the past, future events in the future, and the
    stage at `reference_date` unchanged while increasing all inter-event
    durations by `factor`. Apply ONLY ONCE to newly built journal tables.
    """
    if factor < 1:
        raise ValueError("The scaling factor must be >= 1.")
    ref = pd.Timestamp(reference_date)
    if ref.tzinfo is not None:
        ref = ref.tz_localize(None)
    out = frame.copy()
    for col in _event_date_cols(frame):
        original = pd.to_datetime(out[col], errors="coerce", utc=True).dt.tz_convert(None)
        # Multiplication of TimedeltaArray by a scalar is safe with pandas >=2.
        out[col] = ref + (original - ref) * float(factor)
    for col in _DURATION_COLS.intersection(set(out.columns)):
        if col in {"TotalTime_SubmissionToDecision_Days", "SubmissionToDecisionDays",
                   "TotalTime_SubmissionToDecisionLetter_Days", "TotalTurnaroundDays"}:
            num = pd.to_numeric(out[col], errors="coerce")
            out[col] = num * factor
    return out


def stretch_journal_frames(
    papers: pd.DataFrame,
    assignments: pd.DataFrame,
    reviews: pd.DataFrame,
    *,
    reference_date="2026-10-15",
    factor: float = 3.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Triple all simulated journal time spans, preserving one coherent timeline.

    Called on newly simulated frames, BEFORE their first CSV save.
    Do not call on already stretched frames or the factor compounds.
    """
    p = stretch_frame_dates(papers, reference_date, factor=factor)
    a = stretch_frame_dates(assignments, reference_date, factor=factor)
    r = stretch_frame_dates(reviews, reference_date, factor=factor)

    # Prefer exact calendar-difference over rounding a preexisting duration.
    submit_col, letter_col = "DatePaperSubmitted", "DateDecisionLetterSent"
    if submit_col in p.columns and letter_col in p.columns:
        elapsed = (pd.to_datetime(p[letter_col], errors="coerce")
                   - pd.to_datetime(p[submit_col], errors="coerce")) / pd.Timedelta(days=1)
        if "TotalTime_SubmissionToDecision_Days" in p.columns:
            p["TotalTime_SubmissionToDecision_Days"] = elapsed.round(1)
    return p, a, r


def _asof_status(assignment: pd.Series, snap: pd.Timestamp) -> str:
    status = str(assignment.get("AssignmentStatusAsOf", "")).strip()
    if status and status.lower() not in {"nan", "none"}:
        return status
    dt = pd.to_datetime(assignment.get("DateReviewSubmitted"), errors="coerce")
    if pd.notna(dt) and dt <= snap:
        return "Submitted"
    accepted = pd.to_datetime(assignment.get("DateInvitationAccepted"), errors="coerce")
    due = pd.to_datetime(assignment.get("DateReviewDue"), errors="coerce")
    outcome = str(assignment.get("InviteOutcome", "")).strip().lower()
    resolved = pd.to_datetime(assignment.get("DateInvitationResolved"), errors="coerce")
    if outcome == "decline" and pd.notna(resolved) and resolved <= snap:
        return "Declined"
    if outcome == "no_response" and pd.notna(resolved) and resolved <= snap:
        return "No response"
    if pd.notna(accepted) and accepted <= snap:
        if pd.notna(due) and due < snap:
            return "Overdue"
        return "In review"
    return "Invitation pending"


def _stage(paper: pd.Series, snap: pd.Timestamp) -> str:
    """Use the app's as-of stage when available, or infer it from event dates."""
    stage = str(paper.get("StageAsOf", "")).strip()
    if stage and stage.casefold() not in {"nan", "none"}:
        return stage
    if pd.notna(pd.to_datetime(paper.get("DateDecisionLetterSent"), errors="coerce")) and pd.to_datetime(paper["DateDecisionLetterSent"]) <= snap:
        return "Resolved: decision sent"
    if pd.notna(pd.to_datetime(paper.get("EIC_DecisionDate"), errors="coerce")) and pd.to_datetime(paper["EIC_DecisionDate"]) <= snap:
        return "Waiting: decision letter"
    if pd.notna(pd.to_datetime(paper.get("AE_RecommendationDate"), errors="coerce")) and pd.to_datetime(paper["AE_RecommendationDate"]) <= snap:
        return "Waiting: EIC decision"
    if pd.notna(pd.to_datetime(paper.get("DateAllReviewsReceived"), errors="coerce")) and pd.to_datetime(paper["DateAllReviewsReceived"]) <= snap:
        return "Waiting: AE recommendation"
    if pd.notna(pd.to_datetime(paper.get("DateFirstReviewReceived"), errors="coerce")) and pd.to_datetime(paper["DateFirstReviewReceived"]) <= snap:
        return "In review: partial reviews received"
    if pd.notna(pd.to_datetime(paper.get("DateReviewersFullyAssigned"), errors="coerce")) and pd.to_datetime(paper["DateReviewersFullyAssigned"]) <= snap:
        return "In review: waiting for first review"
    return "Waiting: reviewer assignment"


def prepare_review_turnaround_points(
    papers: pd.DataFrame,
    assignments: pd.DataFrame,
    reviews: pd.DataFrame,
    snapshot,
    recommendations: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """One dot per submitted paper: X=submitted reviews, Y=elapsed days.

    Active papers: elapsed days between submission and the as-of snapshot.
    Resolved papers: final turnaround to decision letter.
    Review count reflects only reviews already submitted by this snapshot.
    """
    if papers.empty:
        return pd.DataFrame()
    snap = pd.Timestamp(snapshot)
    if snap.tzinfo is not None:
        snap = snap.tz_localize(None)
    p = papers.copy()
    p["PaperID"] = p["PaperID"].astype(str).str.replace(r"\.0$", "", regex=True)
    p["DatePaperSubmitted"] = pd.to_datetime(p["DatePaperSubmitted"], errors="coerce")
    p = p[p["DatePaperSubmitted"].notna() & (p["DatePaperSubmitted"] <= snap)].copy()
    if p.empty:
        return p
    p["StageAsOf"] = p.apply(lambda row: _stage(row, snap), axis=1)
    p = p[~p["StageAsOf"].eq("Not yet submitted")].copy()
    p["PaperTitle"] = p.get("PaperTitle", pd.Series("Untitled", index=p.index)).fillna("Untitled").astype(str)

    # Submitted-review dataset is the primary source of the number of reports.
    counts = pd.Series(dtype="int64")
    if not reviews.empty and "PaperID" in reviews.columns and "DateReviewSubmitted" in reviews.columns:
        r = reviews.copy()
        r["PaperID"] = r["PaperID"].astype(str).str.replace(r"\.0$", "", regex=True)
        rd = pd.to_datetime(r["DateReviewSubmitted"], errors="coerce")
        counts = r.loc[rd.notna() & (rd <= snap)].groupby("PaperID").size()
    elif not assignments.empty and "PaperID" in assignments.columns and "DateReviewSubmitted" in assignments.columns:
        a = assignments.copy()
        a["PaperID"] = a["PaperID"].astype(str).str.replace(r"\.0$", "", regex=True)
        ad = pd.to_datetime(a["DateReviewSubmitted"], errors="coerce")
        counts = a.loc[ad.notna() & (ad <= snap)].groupby("PaperID").size()
    p["ReviewCountAsOf"] = p["PaperID"].map(counts).fillna(0).astype(int)

    # Some journals leave a few accepted reviews outstanding after an editorial
    # decision; resolved status is solely determined by the final-letter date.
    letter_dates = pd.to_datetime(p.get("DateDecisionLetterSent", pd.Series(pd.NaT, index=p.index)), errors="coerce")
    done = letter_dates.notna() & (letter_dates <= snap)
    p["ResolutionState"] = np.where(done, "Resolved", "Active")
    p["ElapsedDays"] = np.where(
        done,
        (letter_dates - p["DatePaperSubmitted"]) / pd.Timedelta(days=1),
        (snap - p["DatePaperSubmitted"]) / pd.Timedelta(days=1),
    )
    p["ElapsedDays"] = pd.to_numeric(p["ElapsedDays"], errors="coerce").clip(lower=0).round(1)
    p["TimeType"] = np.where(done, "Final decision-letter turnaround", "Time elapsed as of snapshot")

    for col in ["HandlingAssociateEditorID", "HandlingEIC_ID"]:
        if col not in p.columns:
            p[col] = "Not assigned"
        p[col] = p[col].fillna("Not assigned").astype(str)

    if recommendations is not None and not recommendations.empty and "PaperID" in recommendations.columns:
        rc = recommendations.copy()
        rc["PaperID"] = rc["PaperID"].astype(str).str.replace(r"\.0$", "", regex=True)
        keep = [c for c in ["PaperID", "RuleRecommendedAction", "CombinedPriorityScore"] if c in rc.columns]
        p = p.merge(rc[keep].drop_duplicates("PaperID"), on="PaperID", how="left", suffixes=("", "_rec"))
    if "RuleRecommendedAction" not in p.columns:
        p["RuleRecommendedAction"] = "Not recorded"
    if "CombinedPriorityScore" not in p.columns:
        p["CombinedPriorityScore"] = np.nan
    return p.sort_values(["ReviewCountAsOf", "ElapsedDays", "PaperID"]).reset_index(drop=True)


def _spread_scatter_points(points: pd.DataFrame) -> pd.DataFrame:
    """Deterministic beeswarm: retain the real review count while spreading dots.

    The displayed X coordinate contains at most +/-0.40 jitter. Exact integer
    review counts always remain available in hover/click data.
    """
    out = points.copy()
    out["_yplot"] = np.sqrt(pd.to_numeric(out["ElapsedDays"], errors="coerce").fillna(0).clip(lower=0))
    out["_xplot"] = pd.to_numeric(out["ReviewCountAsOf"], errors="coerce").fillna(0).astype(float)
    out["_jitter"] = 0.0

    # Approximate visible pixel scales for collision avoidance. With five
    # review-count buckets the horizontal distance of 0.08 is ~14-18 px.
    span = max(float(out["_yplot"].max()), 1.0)
    pix_per_y = 475.0 / (span * 1.05)
    max_reviews = max(int(out["ReviewCountAsOf"].max()), 4)
    pix_per_x = max(110.0, 850.0 / (max_reviews + 1))
    lanes = [0.0]
    for step in range(1, 6):
        lanes.extend([0.08 * step, -0.08 * step])

    for count, group in out.groupby("ReviewCountAsOf", sort=True):
        placed = []  # (jitter, sqrt_elapsed)
        ordered = group.sort_values(["_yplot", "PaperID"], kind="stable")
        for idx, row in ordered.iterrows():
            y = float(row["_yplot"])
            candidates = []
            for lane in lanes:
                # Two 11 px circles need roughly 12 px separation.
                min_distance_sq = min(
                    ((lane - px) * pix_per_x) ** 2 + ((y - py) * pix_per_y) ** 2
                    for px, py in placed
                ) if placed else float("inf")
                candidates.append((lane, min_distance_sq))

            # Use the narrowest lane that avoids overlap; for severe stacks,
            # choose the lane with the largest clearance.
            chosen = next((lane for lane, d2 in candidates if d2 >= 13.0 ** 2), None)
            if chosen is None:
                chosen = max(candidates, key=lambda item: item[1])[0]
            out.at[idx, "_jitter"] = chosen
            placed.append((chosen, y))
    out["_xplot"] += out["_jitter"]
    return out


def render_review_turnaround_scatter(
    papers: pd.DataFrame,
    assignments: pd.DataFrame,
    reviews: pd.DataFrame,
    snapshot,
    recommendations: Optional[pd.DataFrame] = None,
):
    """Clickable beeswarm scatter with a condensed but truthfully labelled time axis.

    Top-left represents manuscripts with few submitted reviews and a long
    turnaround/age. Axis labels reflect integer reviews and true days even
    though dot positions use jitter and sqrt spacing to prevent crowding.
    """
    import plotly.graph_objects as go
    import streamlit as st

    points = prepare_review_turnaround_points(
        papers, assignments, reviews, snapshot, recommendations,
    )
    st.subheader("Submitted reviews vs. time taken")
    st.caption(
        "Each dot is one manuscript. The chart spreads papers with equal review "
        "counts so you can see them individually. Colors follow review counts "
        "from red (0) to blue (4). Both axes increase naturally. "
        "**Few reviews + long time = top-left.** Click a dot to inspect its paper. "
        "The time axis uses square-root spacing; tick labels and tooltips show actual days."
    )
    if points.empty:
        st.info("No manuscripts were submitted by this simulation date.")
        return

    view = st.radio(
        "Manuscripts to show",
        ["All", "Active only", "Resolved only"],
        horizontal=True,
        key="review_turnaround_scope",
    )
    if view == "Active only":
        points = points[points["ResolutionState"] == "Active"].copy()
    elif view == "Resolved only":
        points = points[points["ResolutionState"] == "Resolved"].copy()
    if points.empty:
        st.info("No manuscripts match the selected filter.")
        return

    points = _spread_scatter_points(points)
    # Fixed ordered rainbow: the same review count always has the same color,
    # including when switching between Active, Resolved and All filters.
    review_colors = {
        0: "#EF4444",  # Red
        1: "#F59E0B",  # Orange
        2: "#EAB308",  # Yellow
        3: "#22C55E",  # Green
        4: "#3B82F6",  # Blue
    }
    # Keep the full 0-4 scale even when some counts are absent. If the
    # journal later contains more reviews, extend the axis rather than clip.
    max_reviews = max(4, int(points["ReviewCountAsOf"].max()))
    fig = go.Figure()

    for count in range(max_reviews + 1):
        sub = points[points["ReviewCountAsOf"] == count].copy()
        color = review_colors.get(count, "#8B5CF6")  # Violet for 5+ reviews
        label = f"{count} review" if count == 1 else f"{count} reviews"
        # Empty groups still appear in the legend, with no plotted markers.
        # Keeping them makes the color scale clear even if a count is absent.
        fig.add_trace(go.Scatter(
            x=sub["_xplot"] if not sub.empty else [None],
            y=sub["_yplot"] if not sub.empty else [None],
            mode="markers",
            name=label,
            customdata=sub[[
                "PaperID", "PaperTitle", "ResolutionState", "TimeType",
                "ReviewCountAsOf", "ElapsedDays", "StageAsOf",
            ]].to_numpy(dtype=object) if not sub.empty else None,
            marker=dict(
                color=color, size=11, opacity=0.83,
                line=dict(color="rgba(255,255,255,0.7)", width=0.7),
            ),
            selected=dict(marker=dict(size=16, opacity=1.0)),
            unselected=dict(marker=dict(opacity=0.24)),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "Paper: %{customdata[0]}<br>"
                "Reviews submitted: %{customdata[4]}<br>"
                "Elapsed time: %{customdata[5]:.1f} days<br>"
                "Stage: %{customdata[6]}<br>"
                "%{customdata[3]}<extra></extra>"
            ),
        ))

    max_days = max(1.0, float(points["ElapsedDays"].max()))
    # The sqrt transform expands the crowded 30–200 day region while
    # compressing long-tail outliers. Real day ticks remain explicit.
    candidate_days = [0, 15, 30, 45, 60, 90, 120, 180, 240, 360,
                      480, 600, 720, 900, 1200, 1500, 1800, 2400]
    ticks = []
    for day in candidate_days:
        if day > max_days * 1.06:
            continue
        transformed = np.sqrt(float(day))
        if not ticks or transformed - np.sqrt(float(ticks[-1])) >= 1.35:
            ticks.append(day)

    fig.update_xaxes(
        title="Number of reviews submitted",
        tickmode="array", tickvals=list(range(max_reviews + 1)),
        ticktext=[str(x) for x in range(max_reviews + 1)],
        autorange=False,
        range=[-0.52, max_reviews + 0.52],
        zeroline=False, showgrid=True,
        gridcolor="rgba(140,140,140,0.18)",
    )
    fig.update_yaxes(
        title="Time elapsed / turnaround (days, square-root spacing)",
        tickmode="array",
        tickvals=[np.sqrt(float(x)) for x in ticks],
        ticktext=[str(x) for x in ticks],
        autorange=False,
        range=[-0.9, np.sqrt(max_days * 1.12)],
        zeroline=False, showgrid=True,
        gridcolor="rgba(140,140,140,0.18)",
    )
    fig.update_layout(
        height=650,
        hovermode="closest",
        dragmode="select",
        clickmode="event+select",
        margin=dict(l=85, r=25, t=115, b=55),
        legend=dict(orientation="h", x=0, y=1.05, yanchor="bottom",
                    title=dict(text="Submitted reviews"), traceorder="normal",
                    font=dict(size=11)),
    )

    picked_id = None
    try:
        state = st.plotly_chart(
            fig,
            use_container_width=True,
            key="review_turnaround_clickable_scatter",
            on_select="rerun",
            selection_mode="points",
        )
        selection = getattr(state, "selection", None)
        selected_points = getattr(selection, "points", None) if selection is not None else None
        if selected_points:
            item = selected_points[-1]
            custom = item.get("customdata") if isinstance(item, dict) else getattr(item, "customdata", None)
            if isinstance(custom, (list, tuple, np.ndarray)) and len(custom) > 0:
                picked_id = str(custom[0])
            else:
                curve = int(item.get("curve_number", 0))
                idx = int(item.get("point_index", item.get("point_number", 0)))
                picked_id = str(fig.data[curve].customdata[idx][0])
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key="review_turnaround_scatter_legacy")
        st.caption("Update Streamlit for click selection: pip install -U streamlit")
        options = {f"{r.PaperID} - {r.PaperTitle}": str(r.PaperID) for r in points.itertuples()}
        fallback = st.selectbox(
            "Choose manuscript (legacy Streamlit)",
            [None] + list(options),
            format_func=lambda x: x or "Select a paper",
            key="review_turnaround_legacy_select",
        )
        if fallback:
            picked_id = options[fallback]

    if not picked_id:
        st.caption("Click a marker to inspect the manuscript and open Paper POV.")
        return
    row = points[points["PaperID"] == picked_id]
    if row.empty:
        return
    paper = row.iloc[0]
    st.markdown(f"#### Paper {paper['PaperID']}: {paper['PaperTitle']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Submitted reviews", int(paper["ReviewCountAsOf"]))
    c2.metric("Time taken", f"{float(paper['ElapsedDays']):,.1f} days")
    c3.metric("State", paper["ResolutionState"])
    c4.metric("AE", paper["HandlingAssociateEditorID"])
    st.write(
        f"**Current stage:** {paper['StageAsOf']}  \n"
        f"**EIC:** {paper['HandlingEIC_ID']}  \n"
        f"**Time basis:** {paper['TimeType']}  \n"
        f"**Recommended action:** {paper['RuleRecommendedAction']}"
    )

    a = assignments.copy()
    if "PaperID" in a.columns:
        a["PaperID"] = a["PaperID"].astype(str).str.replace(r"\.0$", "", regex=True)
        a = a[a["PaperID"] == picked_id].copy()
    if not a.empty:
        snap = pd.Timestamp(snapshot)
        if "AssignmentStatusAsOf" not in a.columns:
            a["AssignmentStatusAsOf"] = a.apply(_asof_status, axis=1, snap=snap)
        show_cols = [c for c in ["ReviewerID", "AssignmentStatusAsOf", "DateReviewDue", "DateReviewSubmitted", "InviteOutcome"] if c in a.columns]
        if show_cols:
            st.markdown("**Reviewer assignments**")
            st.dataframe(a[show_cols], hide_index=True, use_container_width=True)

    r = reviews.copy()
    if "PaperID" in r.columns and not r.empty:
        r["PaperID"] = r["PaperID"].astype(str).str.replace(r"\.0$", "", regex=True)
        r = r[r["PaperID"] == picked_id]
        if "DateReviewSubmitted" in r.columns:
            rd = pd.to_datetime(r["DateReviewSubmitted"], errors="coerce")
            r = r[rd.notna() & (rd <= pd.Timestamp(snapshot))]
        if not r.empty:
            st.markdown("**Submitted review assessments**")
            cols = [c for c in ["ReviewerID", "Score", "Decision", "Summary"] if c in r.columns]
            st.dataframe(r[cols], hide_index=True, use_container_width=True)

    def _open_paper():
        st.session_state["unified_nav"] = "Paper POV"
        st.session_state["paper_pov_select"] = f"{paper['PaperID']} — {paper['PaperTitle']}"

    st.button(
        "Open this manuscript in Paper POV",
        on_click=_open_paper,
        key=f"review_turnaround_open_{picked_id}",
    )


def prepare_reviewer_efficiency_points(
    reviewers: pd.DataFrame,
    assignments: pd.DataFrame,
    snapshot,
) -> pd.DataFrame:
    """Reviewer-level counts vs average accepted-to-submitted duration.

    Excludes reviewers with no completed review or no valid acceptance date:
    their mean completion time cannot be calculated without inventing values.
    """
    if assignments.empty or "ReviewerID" not in assignments.columns:
        return pd.DataFrame()
    snap = pd.Timestamp(snapshot)
    if snap.tzinfo is not None:
        snap = snap.tz_localize(None)
    a = assignments.copy()
    a["ReviewerID"] = a["ReviewerID"].astype(str)
    for c in ["DateInvitationAccepted", "DateReviewSubmitted", "DateReviewDue"]:
        if c not in a.columns:
            a[c] = pd.NaT
        a[c] = pd.to_datetime(a[c], errors="coerce", utc=True).dt.tz_convert(None)
    complete_mask = (
        a["DateReviewSubmitted"].notna()
        & (a["DateReviewSubmitted"] <= snap)
        & a["DateInvitationAccepted"].notna()
        & (a["DateInvitationAccepted"] <= a["DateReviewSubmitted"])
    )
    done = a.loc[complete_mask].copy()
    if done.empty:
        return pd.DataFrame()
    done["ReviewDays"] = (done["DateReviewSubmitted"] - done["DateInvitationAccepted"]) / pd.Timedelta(days=1)
    done["Late"] = (done["DateReviewDue"].notna()
                    & (done["DateReviewSubmitted"] > done["DateReviewDue"]))
    agg = done.groupby("ReviewerID").agg(
        ReviewsCompleted=("ReviewDays", "count"),
        AverageReviewDays=("ReviewDays", "mean"),
        MedianReviewDays=("ReviewDays", "median"),
        MaximumReviewDays=("ReviewDays", "max"),
        LateFraction=("Late", "mean"),
    ).reset_index()
    for c in ["AverageReviewDays", "MedianReviewDays", "MaximumReviewDays"]:
        agg[c] = agg[c].round(1)
    agg["LatePercent"] = (100 * agg["LateFraction"]).round(1)
    r = reviewers.copy()
    if "ReviewerID" in r.columns:
        r["ReviewerID"] = r["ReviewerID"].astype(str)
        keep = [c for c in ["ReviewerID", "ReviewerPersona", "ReviewerReliabilityTier",
                            "ReviewerName", "ReviewerFocus"] if c in r.columns]
        agg = agg.merge(r[keep].drop_duplicates("ReviewerID"), on="ReviewerID", how="left")
    if "ReviewerPersona" not in agg.columns:
        agg["ReviewerPersona"] = "Peer reviewer"
    if "ReviewerReliabilityTier" not in agg.columns:
        agg["ReviewerReliabilityTier"] = "Not recorded"
    if "ReviewerName" not in agg.columns:
        agg["ReviewerName"] = agg["ReviewerID"]
    agg["ReviewerName"] = agg["ReviewerName"].fillna(agg["ReviewerID"])
    agg["ReviewerPersona"] = agg["ReviewerPersona"].fillna("Peer reviewer")

    # Pending/overdue workload is calculated at the same simulation snapshot.
    active = a[
        a["DateInvitationAccepted"].notna()
        & (a["DateInvitationAccepted"] <= snap)
        & (a["DateReviewSubmitted"].isna() | (a["DateReviewSubmitted"] > snap))
    ]
    active_counts = active.groupby("ReviewerID").size()
    agg["OutstandingReviews"] = agg["ReviewerID"].map(active_counts).fillna(0).astype(int)
    agg["VolumeMedian"] = float(agg["ReviewsCompleted"].median())
    agg["DurationMedian"] = float(agg["AverageReviewDays"].median())
    agg["EfficiencyGroup"] = np.where(
        (agg["ReviewsCompleted"] <= agg["VolumeMedian"])
        & (agg["AverageReviewDays"] >= agg["DurationMedian"]),
        "Few reviews / slow",
        "Other reviewer",
    )
    return agg.sort_values(["ReviewsCompleted", "AverageReviewDays", "ReviewerID"]).reset_index(drop=True)


def render_reviewer_efficiency_scatter(
    reviewers: pd.DataFrame,
    assignments: pd.DataFrame,
    snapshot,
):
    """Interactive reviewer scatter: top-left = low volume + slow."""
    import streamlit as st
    import plotly.graph_objects as go
    points = prepare_reviewer_efficiency_points(reviewers, assignments, snapshot)
    st.subheader("Reviewer workload vs. review completion time")
    st.caption(
        "Each dot is one reviewer. X = completed reviews; Y = average days "
        "from acceptance to submission. Colors progress from red through "
        "orange, yellow and green to blue as review volume increases. "
        "**Few completed reviews and long average time appear in the top-left.** "
        "Dotted lines mark the medians. Click a dot to inspect that reviewer."
    )
    if points.empty:
        st.info("No reviewers have dated, completed assignments at this simulation snapshot.")
        return
    max_count = max(1, int(points["ReviewsCompleted"].max()))
    max_days = max(1.0, float(points["AverageReviewDays"].max()))
    custom = points[["ReviewerID", "ReviewerName", "ReviewerPersona", "OutstandingReviews", "LatePercent"]].to_numpy(dtype=object)
    fig = go.Figure(go.Scatter(
        x=points["ReviewsCompleted"], y=points["AverageReviewDays"],
        mode="markers", customdata=custom,
        marker=dict(
            color=points["ReviewsCompleted"],
            colorscale=REVIEW_RAINBOW,
            cmin=0, cmax=max_count, showscale=True,
            colorbar=dict(title="Completed<br>reviews", tickformat="d", dtick=max(1, int(np.ceil(max_count / 5)))),
            size=13, opacity=0.88,
            line=dict(width=0.7, color="rgba(255,255,255,0.65)"),
        ),
        selected=dict(marker=dict(size=17, opacity=1)),
        unselected=dict(marker=dict(opacity=0.3)),
        hovertemplate=(
            "<b>%{customdata[1]}</b> (%{customdata[0]})<br>"
            "Persona: %{customdata[2]}<br>"
            "Completed reviews: %{x}<br>"
            "Mean completion: %{y:.1f} days<br>"
            "Pending reviews: %{customdata[3]}<br>"
            "Late review rate: %{customdata[4]:.1f}%<extra></extra>"
        ),
    ))
    fig.update_layout(
        height=540, hovermode="closest", dragmode="select",
        clickmode="event+select", showlegend=False,
        margin=dict(l=60, r=30, t=25, b=60),
    )
    fig.update_xaxes(
        title="Number of completed reviews", autorange=False,
        range=[-0.5, max_count + 0.5], tick0=0, dtick=max(1, int(np.ceil(max_count / 20))),
        showgrid=True, gridcolor="rgba(140,140,140,0.18)", zeroline=False,
    )
    fig.update_yaxes(
        title="Mean review duration (days)", autorange=False,
        range=[0, max_days * 1.12], showgrid=True,
        gridcolor="rgba(140,140,140,0.18)", zeroline=False,
    )
    fig.update_layout(coloraxis_showscale=False)
    fig.update_traces(marker_showscale=False)
    fig.add_vline(x=points["VolumeMedian"].iloc[0], line_dash="dot", line_width=1,
                  line_color="rgba(120,120,120,.5)")
    fig.add_hline(y=points["DurationMedian"].iloc[0], line_dash="dot", line_width=1,
                  line_color="rgba(120,120,120,.5)")
    picked = None
    try:
        state = st.plotly_chart(fig, on_select="rerun", selection_mode="points",
                                key="reviewer_efficiency_clickable", use_container_width=True)
        selection = getattr(state, "selection", None)
        selected = getattr(selection, "points", None) if selection is not None else None
        if selected:
            item = selected[-1]
            custom = item.get("customdata") if isinstance(item, dict) else getattr(item, "customdata", None)
            if isinstance(custom, (list, tuple, np.ndarray)) and len(custom):
                picked = str(custom[0])
            else:
                curve = int(item.get("curve_number", 0))
                point = int(item.get("point_index", item.get("point_number", 0)))
                picked = str(fig.data[curve].customdata[point][0])
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key="reviewer_efficiency_legacy")
        st.caption("Upgrade Streamlit for clickable markers: pip install -U streamlit")
        choice = st.selectbox("Select reviewer", [None] + points["ReviewerID"].tolist(),
                              key="reviewer_efficiency_fallback")
        picked = choice
    if not picked:
        st.caption("Click a point to see the reviewer's history and assignment details.")
        return
    row = points[points["ReviewerID"] == picked]
    if row.empty:
        return
    rr = row.iloc[0]
    st.markdown(f"#### {rr['ReviewerName']} — {rr['ReviewerPersona']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Completed", int(rr["ReviewsCompleted"]))
    c2.metric("Mean duration", f"{rr['AverageReviewDays']:.1f} days")
    c3.metric("Late review rate", f"{rr['LatePercent']:.1f}%")
    c4.metric("Open assignments", int(rr["OutstandingReviews"]))
    a = assignments[assignments["ReviewerID"].astype(str) == picked].copy()
    cols = [c for c in ["PaperID", "AssignmentID", "DateInvitationAccepted", "DateReviewDue",
                        "DateReviewSubmitted", "AssignmentStatusAsOf"] if c in a.columns]
    if cols:
        st.dataframe(a[cols], use_container_width=True, hide_index=True)

    def _open_reviewer():
        st.session_state["unified_nav"] = "Reviewer POV"
        st.session_state["reviewer_pov_select"] = picked

    st.button("Open this reviewer in Reviewer POV", on_click=_open_reviewer,
              key=f"reviewer_efficiency_open_{picked}")
