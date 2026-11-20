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


def render_review_turnaround_scatter(
    papers: pd.DataFrame,
    assignments: pd.DataFrame,
    reviews: pd.DataFrame,
    snapshot,
    recommendations: Optional[pd.DataFrame] = None,
):
    """Clickable scatter. Bottom-right = fewest submitted reviews + longest time.

    On supported Streamlit versions, clicking a dot reveals the paper details
    below and provides an action to open the Paper POV. Older versions show a
    selectbox fallback; upgrade Streamlit to enable point-click selection.
    """
    import streamlit as st  # import here so builder can run without Streamlit

    points = prepare_review_turnaround_points(
        papers, assignments, reviews, snapshot, recommendations
    )
    st.subheader("Submitted reviews vs. time taken")
    st.caption(
        "Each dot is one manuscript. Active papers show time elapsed to the selected "
        "simulation date; resolved papers show time to the final decision letter. "
        "Both axes are reversed so **few reviews + long time = bottom-right**. "
        "Click any dot to inspect the paper."
    )
    if points.empty:
        st.info("No manuscripts were submitted by this simulation date.")
        return
    import plotly.graph_objects as go

    stage_names = points["StageAsOf"].dropna().unique().tolist()
    palette = px.colors.qualitative.Safe + px.colors.qualitative.Plotly
    colors = {stage: palette[i % len(palette)] for i, stage in enumerate(stage_names)}
    fig = go.Figure()
    # One trace per stage. Explicit customdata includes PaperID so the click
    # can be tied to a persistent manuscript regardless of sort order.
    for stage in stage_names:
        sub = points[points["StageAsOf"] == stage]
        fig.add_trace(go.Scatter(
            x=sub["ReviewCountAsOf"],
            y=sub["ElapsedDays"],
            mode="markers",
            name=stage,
            customdata=sub[["PaperID", "PaperTitle", "ResolutionState", "TimeType"]].to_numpy(dtype=object),
            marker=dict(color=colors[stage], size=13, opacity=0.82,
                        line=dict(width=1, color="rgba(35,35,35,.5)")),
            selected=dict(marker=dict(opacity=1, size=18)),
            unselected=dict(marker=dict(opacity=0.4)),
            hovertemplate=(
                "<b>%{customdata[1]}</b><br>"
                "Paper ID: %{customdata[0]}<br>"
                "Submitted reviews: %{x}<br>"
                "Time: %{y:.1f} days<br>"
                "Status: %{customdata[2]}<br>"
                "%{customdata[3]}<extra></extra>"
            ),
        ))
    fig.update_layout(
        height=570, hovermode="closest", dragmode="select",
        legend_title_text="Current stage", margin=dict(l=45, r=20, t=20, b=50),
    )
    fig.update_xaxes(
        title="Reviews submitted (fewer on the right)",
        autorange="reversed", dtick=1, zeroline=False,
        rangemode="tozero",
    )
    fig.update_yaxes(
        title="Time elapsed / turnaround (days; longer at the bottom)",
        autorange="reversed", zeroline=False, rangemode="tozero",
    )
    picked_id = None
    try:
        state = st.plotly_chart(
            fig, use_container_width=True,
            key="review_turnaround_clickable_scatter",
            on_select="rerun", selection_mode="points",
        )
        selection = getattr(state, "selection", None)
        selected_points = getattr(selection, "points", None) if selection is not None else None
        if selected_points:
            item = selected_points[-1]
            # Streamlit's supported selection object uses `customdata`
            # when provided. Map via the displayed trace if absent.
            custom = item.get("customdata") if isinstance(item, dict) else getattr(item, "customdata", None)
            if isinstance(custom, (list, tuple, np.ndarray)) and len(custom) > 0:
                picked_id = str(custom[0])
            else:
                curve = int(item.get("curve_number", 0))
                idx = int(item.get("point_index", item.get("point_number", 0)))
                picked_id = str(fig.data[curve].customdata[idx][0])
    except TypeError:
        # Streamlit <1.35 lacks Plotly event selection.
        st.plotly_chart(fig, use_container_width=True, key="review_turnaround_scatter_legacy")
        st.caption("To click individual dots, update Streamlit: pip install -U streamlit")
        options = {f"{r.PaperID} — {r.PaperTitle}": str(r.PaperID) for r in points.itertuples()}
        picked_id = st.selectbox(
            "Select paper to inspect (legacy Streamlit fallback)",
            [None] + list(options),
            format_func=lambda x: x or "Choose a paper",
            key="review_turnaround_legacy_select",
        )
        if picked_id:
            picked_id = options[picked_id]

    if not picked_id:
        st.caption("Select a point to display its manuscript and reviewer details.")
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
        display_cols = [c for c in ["ReviewerID", "AssignmentStatusAsOf", "DateReviewDue", "DateReviewSubmitted", "InviteOutcome"] if c in a.columns]
        if display_cols:
            st.markdown("**Reviewer assignments**")
            st.dataframe(a[display_cols], hide_index=True, use_container_width=True)

    r = reviews.copy()
    if "PaperID" in r.columns and not r.empty:
        r["PaperID"] = r["PaperID"].astype(str).str.replace(r"\.0$", "", regex=True)
        r = r[r["PaperID"] == picked_id]
        if "DateReviewSubmitted" in r.columns:
            sd = pd.to_datetime(r["DateReviewSubmitted"], errors="coerce")
            r = r[sd.notna() & (sd <= pd.Timestamp(snapshot))]
        if not r.empty:
            st.markdown("**Submitted review assessments**")
            cols = [c for c in ["ReviewerID", "Score", "Decision", "Summary"] if c in r.columns]
            st.dataframe(r[cols], hide_index=True, use_container_width=True)

    def _open_paper():
        # Callback fires before next script rerun, permitting widget state
        # changes for the existing navigation and Paper POV selectbox.
        st.session_state["unified_nav"] = "Paper POV"
        st.session_state["paper_pov_select"] = f"{paper['PaperID']} — {paper['PaperTitle']}"

    st.button("Open this manuscript in Paper POV", on_click=_open_paper,
              key=f"review_turnaround_open_{picked_id}")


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
    """Interactive reviewer-performance scatter: bottom-right = low volume + slow."""
    import streamlit as st
    import plotly.graph_objects as go
    points = prepare_reviewer_efficiency_points(reviewers, assignments, snapshot)
    st.subheader("Reviewer workload vs. review completion time")
    st.caption(
        "Each dot is one reviewer. X = number of reviews completed, "
        "Y = average days from accepting a review to submitting it. "
        "**Few completed reviews and long average time appear in the bottom-right**. "
        "Click a dot to inspect that reviewer."
    )
    if points.empty:
        st.info("No reviewers have dated, completed assignments at this simulation snapshot.")
        return
    fig = go.Figure()
    for name, color in [("Few reviews / slow", "#D97757"), ("Other reviewer", "#4885A6")]:
        sub = points[points["EfficiencyGroup"] == name]
        if sub.empty:
            continue
        custom = sub[["ReviewerID", "ReviewerName", "ReviewerPersona", "OutstandingReviews", "LatePercent"]].to_numpy(dtype=object)
        fig.add_trace(go.Scatter(
            x=sub["ReviewsCompleted"], y=sub["AverageReviewDays"],
            mode="markers", name=name, customdata=custom,
            marker=dict(color=color, size=14, opacity=0.83,
                        line=dict(width=1, color="rgba(40,40,40,.6)")),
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
        legend_title_text="Reviewer group", margin=dict(l=50, r=20, t=20, b=55),
    )
    fig.update_xaxes(title="Completed reviews (fewer on right)", autorange="reversed", dtick=1)
    fig.update_yaxes(title="Mean review duration (days; slower at bottom)", autorange="reversed")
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
