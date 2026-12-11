"""Paper-first editorial email assistant for the unified journal Streamlit app.

Features
--------
* Select a manuscript first and inspect every reviewer assignment/status.
* Select a specific reviewer to draft a status-appropriate message.
* Draft messages to the AE, invite a replacement reviewer, or invite an
  adjudicating reviewer from the same paper-centred screen.
* Three materially different tones: Collegial, Direct, Firm.
* Uses the editorial context and four-task prompt architecture in email prompts.docx.
* AI generation is optional. A context-aware local draft is available without an API key.
* Drafts can be edited and saved to CSV. No email is sent.

Integration
-----------
from paper_first_email_assistant import render_paper_first_email_assistant

if selected_tab == "Communications":
    render_paper_first_email_assistant(
        papers=paper_state,
        assignments=assignment_state,
        reviews=reviews,
        reviewers=reviewers,
        snapshot=snapshot,
        messages_file=MESSAGES_FILE,
    )

Expected core columns (aliases are supported):
Papers: PaperID, PaperTitle, StageAsOf, DatePaperSubmitted,
        HandlingAssociateEditorID, HandlingEIC_ID
Assignments: PaperID, AssignmentID, ReviewerID, DateReviewerInvited,
             DateInvitationAccepted, DateReviewDue, DateReviewSubmitted,
             InviteOutcome, NumRemindersSent, DateLastReminderSent
Reviews: PaperID, ReviewerID, DateReviewSubmitted, Decision, Score,
         Summary, Strengths, Weaknesses, Relevance, Conclusion
Reviewers: ReviewerID, ReviewerName (or FullName/Name), Email, Persona
"""
from __future__ import annotations

# PAPER_WORKFLOW_UPDATE_V1
from journal_paper_workflow import enrich_context, adjust_local_draft, validate_draft_context, prepare_message_context, ensure_editor_details, save_draft_csv
# RICH_EMAIL_CONTEXT_V2
from journal_paper_workflow import rich_local_draft, finalize_rich_draft

import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


# ---------------------------------------------------------------------------
# Prompt architecture: shared system prompt + task-specific strategy.
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are an experienced Editor-in-Chief assistant for an academic journal.
Compose professional, tactful, persuasive emails that help advance peer review.
Use the supplied editorial records to understand the situation. Respect
reviewers' and editors' voluntary contributions and competing obligations.
Clearly explain what action is needed and why timely action matters.
Personalize using relevant facts, but avoid unnecessary detail. Never invent
deadlines, promises, reviewer opinions, prior reminders, or history. Omit
unavailable information. Keep emails concise, normally 150-300 words.
Produce a subject line and email body suitable for review and approval by the
EIC. Return ONLY valid JSON: {\"subject\": \"...\", \"body\": \"...\"}.
This is a draft only. Never claim that an email has been sent."""

TASK_STRATEGIES = {
    "Overdue review reminder": """Write to a reviewer whose accepted review assignment is overdue. Consider
number of days overdue, past punctuality, previous reminders, whether other
reviews have arrived, and any extension request. Thank the reviewer, explain
that timely completion helps avoid further delay for the authors, and request
submission within a reasonable timeframe or an updated expected completion
date. Adapt the language to the reviewer's history; do not call a normally
reliable reviewer habitually late.""",
    "Invitation follow-up": """Write to a reviewer who has been invited but has not yet responded. Refer to
the invitation date if recorded. Ask whether they are able to review the paper;
make it easy for them to decline if unavailable. Do not imply that they already
accepted the assignment.""",
    "Progress check": """Write a light-touch progress check to a reviewer whose accepted review is
not yet overdue. Thank them, mention the due date if recorded, and ask whether
they anticipate any difficulty meeting it. Do not describe the review as late.""",
    "Thank reviewer for submitted report": """Write to a reviewer who has submitted their report. Thank them for their time
and contribution. Do not ask them to submit a review that is already recorded
as submitted. If the EIC's optional note requests clarification, politely ask
only for that clarification.""",
    "Acknowledge decline": """Write a brief, gracious acknowledgement to a reviewer who declined the
invitation. Thank them for letting the journal know and leave the relationship
on good terms. Do not ask them to complete the review.""",
    "Reviewer recruitment update": """Write to the Associate Editor about reviewer recruitment. Consider time since
AE assignment, invitations issued, accepted, declined and unanswered invitations,
and the target review count. Acknowledge recruitment difficulty when relevant.
Ask for a concrete next action, such as sending additional invitations or
providing an update on recruitment obstacles.""",
    "Additional reviewer / disagreement": """Write to the Associate Editor about whether another reviewer is warranted.
Summarize completed and pending reviews, recommendations and disagreement.
Distinguish insufficient review coverage from disagreement that may be resolved
through editorial judgment. Encourage the AE to decide whether another
independent review is necessary; do not automatically demand one. Do not infer
substantive concerns from scores alone.""",
    "AE recommendation reminder": """Write to an Associate Editor whose recommendation is pending despite the
availability of the required reviews. Summarize reviewer recommendations,
agreement or disagreement, and substantive concerns only where recorded.
Mention how long the reviews have been available and why a timely recommendation
is desirable. Ask for a recommendation or an update on outstanding issues.
Never recommend acceptance or rejection on behalf of the AE.""",
    "General AE status update": """Write to the Associate Editor requesting a concise status update on this
manuscript. Summarize the verified editorial facts and ask what next action or
support is needed. Do not imply that the AE is late unless the data establishes
that fact.""",
    "Replacement reviewer invitation": """Write an invitation to a prospective replacement reviewer. Explain that the
journal is seeking an independent expert to review the manuscript, give the
title and a concise topic description if available, and ask whether they are
available. Do not identify or criticize the reviewer being replaced. Include
the due date only if it is explicitly recorded or supplied in the EIC note.""",
    "Adjudicating reviewer invitation": """Write an invitation to an independent adjudicating reviewer because the
existing reports differ materially or leave an important issue unresolved.
Describe the nature of the disagreement neutrally and only from recorded review
content. Do not reveal reviewer identities or attribute comments to individuals.
Ask whether the recipient can provide an independent assessment.""",
}

TONE_STRATEGIES = {
    "Collegial": """Use a warm, human and appreciative style. Open with a brief courteous
sentence. Acknowledge the recipient's contribution and competing commitments.
Make the request gently (for example, 'Could you let us know...'). Offer
flexibility where appropriate. Avoid bureaucratic phrasing and avoid sounding
like an automated notice.""",
    "Direct": """Use a concise, businesslike editorial-office style. Put the manuscript
and current status early. State the relevant dates/counts plainly, then make
one explicit request with a clear next action. Avoid lengthy pleasantries,
excessive cushioning, and vague phrases. Keep the message efficient.""",
    "Firm": """Use a noticeably firmer but still courteous editorial tone. Acknowledge
prior reminders or delays when recorded. State the consequence for the review
process (for example, the journal may need to make alternative arrangements)
when appropriate. Ask for a clear commitment or response. Do not threaten,
shame, guilt-trip, or invent a deadline. Do not treat a first minor delay as
repeated misconduct.""",
}

TONE_DESCRIPTIONS = {
    "Collegial": "Warm and appreciative; assumes good intent and offers flexibility.",
    "Direct": "Concise and factual; makes the requested next action unmistakable.",
    "Firm": "More urgent and explicit; addresses repeated delay without threats.",
}


# ---------------------------------------------------------------------------
# Data helpers / schema aliases.
# ---------------------------------------------------------------------------
def _find_col(df: pd.DataFrame | None, *names: str):
    if not isinstance(df, pd.DataFrame):
        return None
    lookup = {str(c).strip().casefold(): c for c in df.columns}
    for name in names:
        if name.casefold() in lookup:
            return lookup[name.casefold()]
    return None


def _clean(value: Any, default: str = "Not recorded") -> str:
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if text.casefold() in {"", "nan", "nat", "none", "null"}:
        return default
    # Repair common UTF-8 mojibake from CSV exports.
    replacements = {
        "Ã¢â‚¬Å“": " œ", "Ã¢â‚¬Â": " ", "Ã¢â‚¬\x9d": " ", "Ã¢â‚¬\x9c": " œ",
        "Ã¢â‚¬â„¢": " ™", "Ã¢â‚¬Ëœ": " ˜", "Ã¢â‚¬ œ": " “", "Ã¢â‚¬ ": " ”",
        "Ã¢â‚¬Â¦": " ¦", "Ã‚Â ": " ", "Ã‚": "",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    try:
        from ftfy import fix_text  # optional, best-effort
        text = fix_text(text)
    except Exception:
        pass
    return text


def _row_value(row, *names, default=None):
    if row is None:
        return default
    try:
        lookup = {str(c).strip().casefold(): c for c in row.index}
    except Exception:
        return default
    for name in names:
        col = lookup.get(name.casefold())
        if col is not None:
            value = row[col]
            try:
                if pd.isna(value):
                    continue
            except (TypeError, ValueError):
                pass
            if str(value).strip().casefold() not in {"", "nan", "nat", "none", "null"}:
                return value
    return default


def _timestamp(value):
    try:
        dt = pd.to_datetime(value, errors="coerce")
        return pd.NaT if pd.isna(dt) else pd.Timestamp(dt)
    except Exception:
        return pd.NaT


def _asof(snapshot):
    dt = _timestamp(snapshot)
    if pd.isna(dt):
        dt = pd.Timestamp.today().normalize()
    # Keep timezone-naive comparisons consistent with typical CSV data.
    try:
        if dt.tzinfo is not None:
            dt = dt.tz_localize(None)
    except Exception:
        pass
    return dt


def _safe_date(value):
    dt = _timestamp(value)
    return dt.strftime("%d %b %Y") if pd.notna(dt) else "Not recorded"


def _days_between(start, end):
    a, b = _timestamp(start), _timestamp(end)
    if pd.isna(a) or pd.isna(b):
        return None
    try:
        if a.tzinfo is not None:
            a = a.tz_localize(None)
        if b.tzinfo is not None:
            b = b.tz_localize(None)
    except Exception:
        pass
    return int((b.normalize() - a.normalize()).days)


def _safe_int(value, default=0):
    try:
        if value is None or pd.isna(value) or str(value).strip() in {"", " ”", "-"}:
            return default
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _paper_id(value):
    text = _clean(value, "")
    return text[:-2] if text.endswith(".0") else text


def _paper_rows(df, paper_id):
    col = _find_col(df, "PaperID", "Paper_ID", "ManuscriptID", "Manuscript_ID")
    if col is None:
        return df.iloc[:0].copy()
    return df[df[col].map(_paper_id) == _paper_id(paper_id)].copy()


def _reviewer_row(reviewers, reviewer_id):
    col = _find_col(reviewers, "ReviewerID", "Reviewer_ID")
    if col is None:
        return None
    rows = reviewers[reviewers[col].astype(str) == str(reviewer_id)]
    return rows.iloc[0] if not rows.empty else None


def _review_records(reviews, paper_id, snapshot, paper_assignments=None):
    rows = _paper_rows(reviews, paper_id)
    date_col = _find_col(rows, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted", "ReviewDate")
    if date_col:
        dates = pd.to_datetime(rows[date_col], errors="coerce", utc=True).dt.tz_convert(None)
        rows = rows[dates.notna() & (dates <= snapshot)]
    else:
        # Some review exports omit the review date. In that case, only include
        # reviewers whose assignment record confirms submission by this snapshot.
        rid_col = _find_col(rows, "ReviewerID", "Reviewer_ID")
        assignment_rid = _find_col(paper_assignments, "ReviewerID", "Reviewer_ID") if isinstance(paper_assignments, pd.DataFrame) else None
        assignment_submitted = _find_col(paper_assignments, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted") if isinstance(paper_assignments, pd.DataFrame) else None
        if rid_col and assignment_rid and assignment_submitted:
            submitted_dates = pd.to_datetime(paper_assignments[assignment_submitted], errors="coerce", utc=True).dt.tz_convert(None)
            valid_ids = set(paper_assignments.loc[submitted_dates.notna() & (submitted_dates <= snapshot), assignment_rid].astype(str))
            rows = rows[rows[rid_col].astype(str).isin(valid_ids)]
        else:
            rows = rows.iloc[:0].copy()
    return rows


def _review_for_reviewer(review_rows, reviewer_id):
    rid_col = _find_col(review_rows, "ReviewerID", "Reviewer_ID")
    if rid_col is None:
        return None
    selected = review_rows[review_rows[rid_col].astype(str) == str(reviewer_id)]
    return selected.iloc[-1] if not selected.empty else None


def _reviewer_label(reviewers, reviewer_id):
    row = _reviewer_row(reviewers, reviewer_id)
    name = _row_value(row, "ReviewerName", "FullName", "Name", "DisplayName", default=None)
    email = _row_value(row, "Email", "ReviewerEmail", "EmailAddress", default=None)
    persona = _row_value(row, "ReviewerPersona", "Persona", "ReviewerType", default=None)
    display = _clean(name, str(reviewer_id)) if name else str(reviewer_id)
    return display, _clean(email, "") if email else "", _clean(persona, "") if persona else ""


def _assignment_status(row, snapshot, review_row=None):
    """Derive reviewer status strictly as of the selected simulation snapshot."""
    submitted_value = _row_value(row, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted")
    if review_row is not None:
        submitted_value = _row_value(review_row, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted", default=submitted_value)
    submitted_dt = _timestamp(submitted_value)
    if pd.notna(submitted_dt):
        try:
            if submitted_dt.tzinfo is not None:
                submitted_dt = submitted_dt.tz_localize(None)
        except Exception:
            pass
        if submitted_dt <= snapshot:
            return "Submitted", submitted_dt

    # Respect explicit as-of status if the dataset provides it.
    explicit = _clean(_row_value(row, "AssignmentStatusAsOf", "StatusAsOf", "AssignmentStatus"), "").casefold()
    outcome = _clean(_row_value(row, "InviteOutcome", "InvitationOutcome"), "").casefold()
    decline_dt = _timestamp(_row_value(row, "DateInvitationDeclined", "DateDeclined", "DeclinedDate"))
    no_response_dt = _timestamp(_row_value(row, "DateNoResponse", "DateInvitationExpired", "InvitationExpiryDate"))
    accepted_dt = _timestamp(_row_value(row, "DateInvitationAccepted", "DateAccepted", "AcceptanceDate"))
    invited_dt = _timestamp(_row_value(row, "DateReviewerInvited", "DateInvited", "InvitationDate"))
    due_dt = _timestamp(_row_value(row, "DateReviewDue", "ReviewDueDate", "DueDate"))
    for name, dt in [("decline", decline_dt), ("no_response", no_response_dt), ("accepted", accepted_dt), ("invited", invited_dt), ("due", due_dt)]:
        if pd.notna(dt):
            try:
                if dt.tzinfo is not None:
                    if name == "decline": decline_dt = dt.tz_localize(None)
                    elif name == "no_response": no_response_dt = dt.tz_localize(None)
                    elif name == "accepted": accepted_dt = dt.tz_localize(None)
                    elif name == "invited": invited_dt = dt.tz_localize(None)
                    elif name == "due": due_dt = dt.tz_localize(None)
            except Exception:
                pass

    # A scheduled invitation cannot already have been declined/accepted at this snapshot.
    if pd.notna(invited_dt) and invited_dt > snapshot:
        return "Invitation scheduled", invited_dt

    if "declin" in explicit or "declin" in outcome:
        if pd.isna(decline_dt) or decline_dt <= snapshot:
            return "Declined", pd.NaT
    if "no response" in explicit or "no_response" in explicit or "no response" in outcome or "no_response" in outcome:
        if pd.isna(no_response_dt) or no_response_dt <= snapshot:
            return "No Response", pd.NaT

    # If the acceptance date is in the future, it is not accepted yet at this snapshot.
    accepted_asof = pd.notna(accepted_dt) and accepted_dt <= snapshot
    if not accepted_asof and ("accept" in explicit or "accept" in outcome) and pd.isna(accepted_dt):
        # A date-less acceptance can be counted only when an explicit as-of state says accepted.
        accepted_asof = "accept" in explicit

    if accepted_asof:
        if pd.isna(due_dt):
            return "Accepted - due date missing", pd.NaT
        if due_dt < snapshot.normalize():
            return "Overdue", due_dt
        return "Accepted - not due", due_dt

    # A future invitation/acceptance should not be counted as an active invitation yet.
    if pd.notna(invited_dt) and invited_dt > snapshot:
        return "Invitation scheduled", invited_dt
    if "invited" in explicit or "pending" in explicit or (pd.notna(invited_dt) and invited_dt <= snapshot):
        return "Invitation Pending", invited_dt
    if "declin" in outcome:
        return "Declined", pd.NaT
    return "Status unavailable", pd.NaT


def _review_summary(review_rows):
    decision_col = _find_col(review_rows, "Decision", "Recommendation", "ReviewerRecommendation", "ReviewRecommendation")
    decisions = review_rows[decision_col].fillna("Not recorded").astype(str).value_counts().to_dict() if decision_col else {}
    score_col = _find_col(review_rows, "Score", "OverallScore", "Rating")
    scores = pd.to_numeric(review_rows[score_col], errors="coerce").dropna() if score_col else pd.Series(dtype=float)
    score_range = round(float(scores.max() - scores.min()), 2) if len(scores) >= 2 else None
    concerns = []
    for field in ["Weaknesses", "Summary", "Conclusion"]:
        col = _find_col(review_rows, field)
        if col:
            for val in review_rows[col].dropna().tolist():
                text = _clean(val, "")
                if text and text not in concerns:
                    concerns.append(text[:650])
                if len(concerns) >= 4:
                    break
        if len(concerns) >= 4:
            break
    return {
        "completed_reviews": int(len(review_rows)),
        "recommendation_distribution": {str(k): int(v) for k, v in decisions.items()},
        "score_range": score_range,
        "reviewer_concerns": concerns,
    }


def _build_assignment_view(paper_assignments, review_rows, reviewers, snapshot):
    records = []
    for idx, row in paper_assignments.iterrows():
        rid = _row_value(row, "ReviewerID", "Reviewer_ID", default="Unknown")
        review_row = _review_for_reviewer(review_rows, rid)
        status, due_or_event = _assignment_status(row, snapshot, review_row)
        name, email, persona = _reviewer_label(reviewers, rid)
        due = _timestamp(_row_value(row, "DateReviewDue", "ReviewDueDate", "DueDate"))
        accepted = _timestamp(_row_value(row, "DateInvitationAccepted", "DateAccepted", "AcceptanceDate"))
        invited = _timestamp(_row_value(row, "DateReviewerInvited", "DateInvited", "InvitationDate"))
        submitted = _timestamp(_row_value(row, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted"))
        if review_row is not None:
            submitted = _timestamp(_row_value(review_row, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted", default=submitted))
        overdue_days = None
        if status == "Overdue" and pd.notna(due):
            overdue_days = max(0, int((snapshot.normalize() - due.normalize()).days))
        decision = _clean(_row_value(review_row, "Decision", "Recommendation", "ReviewerRecommendation"), "") if review_row is not None else ""
        score = _row_value(review_row, "Score", "OverallScore", "Rating") if review_row is not None else None
        records.append({
            "_index": idx,
            "AssignmentID": _clean(_row_value(row, "AssignmentID", "Assignment_ID"), str(idx)),
            "ReviewerID": str(rid),
            "Reviewer": name,
            "Status": status,
            "Invited": _safe_date(invited),
            "Accepted": _safe_date(accepted),
            "Due": _safe_date(due),
            "Submitted": _safe_date(submitted),
            "Days overdue": overdue_days if overdue_days is not None else " ”",
            "Recommendation": decision or " ”",
            "Score": score if score is not None else " ”",
            "Persona": persona or " ”",
            "Email": email,
        })
    result = pd.DataFrame(records)
    if not result.empty:
        status_order = {
            "Overdue": 0,
            "Submitted": 1,
            "Accepted - not due": 2,
            "Accepted - due date missing": 3,
            "Invitation Pending": 4,
            "No Response": 5,
            "Declined": 6,
            "Invitation scheduled": 7,
            "Status unavailable": 8,
        }
        result["_status_order"] = result["Status"].map(status_order).fillna(99)
        result = result.sort_values(["_status_order", "ReviewerID"]).drop(columns=["_status_order"])
    return result


def _target_review_count(paper):
    value = _row_value(paper, "TargetNumberOfReviewers", "TargetReviewers", "TargetReviewCount", "RequiredReviewCount", "NumReviewsRequired")
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _paper_context(paper, assignment_view, review_rows, snapshot):
    paper_id = _row_value(paper, "PaperID", "Paper_ID", "ManuscriptID")
    title = _clean(_row_value(paper, "PaperTitle", "Title", "ManuscriptTitle"), "Untitled manuscript")
    stage = _clean(_row_value(paper, "StageAsOf", "CurrentStatus", "PaperStatus", "Status"))
    ae = _clean(_row_value(paper, "HandlingAssociateEditorID", "AssociateEditorID", "AE_ID", "HandlingAEID"), "Associate Editor")
    eic = _clean(_row_value(paper, "HandlingEIC_ID", "EditorInChiefID", "EIC_ID"), "Editor-in-Chief")
    counts = assignment_view["Status"].value_counts().to_dict() if not assignment_view.empty else {}
    summary = _review_summary(review_rows)
    target = _target_review_count(paper)
    submitted = int(counts.get("Submitted", 0))
    accepted_pending = int(counts.get("Overdue", 0) + counts.get("Accepted - not due", 0) + counts.get("Accepted - due date missing", 0))
    invited_pending = int(counts.get("Invitation Pending", 0))
    declined = int(counts.get("Declined", 0))
    no_response = int(counts.get("No Response", 0))
    last_review = None
    rdate = _find_col(review_rows, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted", "ReviewDate")
    if rdate and not review_rows.empty:
        dates = pd.to_datetime(review_rows[rdate], errors="coerce").dropna()
        if not dates.empty:
            last_review = dates.max()
    assigned_ae_date = _row_value(paper, "DateAssignedToAE", "DateAssignedToAssociateEditor", "AEAssignmentDate", "DateAEAssigned")
    all_reviews_date = _row_value(paper, "DateAllReviewsReceived", "AllReviewsReceivedDate", "ReviewPhaseClosedDateAtEnd")
    return {
        "paper_id": str(paper_id),
        "paper_title": title,
        "stage": stage,
        "submission_date": _safe_date(_row_value(paper, "DatePaperSubmitted", "SubmissionDate", "DateSubmitted")),
        "days_since_submission": _days_between(_row_value(paper, "DatePaperSubmitted", "SubmissionDate", "DateSubmitted"), snapshot),
        "submission_round": _clean(_row_value(paper, "SubmissionRound", "ReviewRound", "CurrentRound")),
        "AE_id": ae,
        "EIC_id": eic,
        "date_assigned_to_AE": _safe_date(assigned_ae_date),
        "days_since_AE_assignment": _days_between(assigned_ae_date, snapshot),
        "target_review_count": target if target is not None else "Not recorded",
        "reviewer_status_counts": {str(k): int(v) for k, v in counts.items()},
        "submitted_reviews": submitted,
        "accepted_reviews_pending": accepted_pending,
        "invitations_pending": invited_pending,
        "declined_invitations": declined,
        "no_response_invitations": no_response,
        "review_results": summary,
        "last_review_arrived": _safe_date(last_review),
        "days_since_last_review": _days_between(last_review, snapshot) if last_review is not None else None,
        "all_reviews_received_date": _safe_date(all_reviews_date),
        "days_since_all_reviews_received": _days_between(all_reviews_date, snapshot),
    }


def _system_recommendation(context):
    counts = context["reviewer_status_counts"]
    target = context["target_review_count"]
    submitted = context["submitted_reviews"]
    declined = context["declined_invitations"]
    overdue = counts.get("Overdue", 0)
    distribution = context["review_results"]["recommendation_distribution"]
    score_range = context["review_results"]["score_range"]
    stage = context["stage"].casefold()
    enough = isinstance(target, int) and submitted >= target
    disagree = len(distribution) >= 2 or (score_range is not None and score_range >= 2.0)
    if declined > 0 and isinstance(target, int) and submitted + context["accepted_reviews_pending"] < target:
        return "Invite replacement reviewer", f"{declined} reviewer(s) declined and the current panel may be below the target of {target}."
    if disagree and submitted >= 2:
        return "Consider adjudicating reviewer", "The submitted reports show materially different recommendations or scores."
    if overdue:
        return "Follow up with overdue reviewer", f"{overdue} accepted reviewer(s) are past their recorded deadline."
    if "waiting: ae recommendation" in stage and (enough or target is None):
        return "Request AE recommendation", "The manuscript is awaiting an editorial recommendation and review coverage appears sufficient."
    if isinstance(target, int) and submitted < target:
        return "Ask AE to recruit / complete reviews", f"{target - submitted} more submitted review(s) are needed to reach the target of {target}."
    return "Review paper status", "Review the reviewer panel and decide whether an editorial follow-up is needed."


# ---------------------------------------------------------------------------
# Local fallback drafting. Each tone has a distinct rhetorical structure.
# ---------------------------------------------------------------------------
def _signoff(tone):
    if tone == "Collegial":
        return "With thanks and best wishes,\nEditorial Office"
    if tone == "Direct":
        return "Best regards,\nEditorial Office"
    return "Regards,\nEditorial Office"


def _greeting(name, role):
    if role == "Reviewer":
        return f"Dear {name},"
    return f"Dear {name},"


def _compose_local(task, tone, ctx, optional_note=""):
    paper = ctx["paper"]
    title = paper["paper_title"]
    pid = paper["paper_id"]
    recipient = ctx["recipient_name"]
    role = ctx["recipient_role"]
    greeting = _greeting(recipient, role)
    close = _signoff(tone)
    extra = f"\n\nAdditional note from the Editor-in-Chief: {optional_note.strip()}" if optional_note.strip() else ""

    if task == "Overdue review reminder":
        due = ctx["selected_reviewer"].get("due_date", "Not recorded")
        days = ctx["selected_reviewer"].get("days_overdue", 0)
        reminders = ctx["selected_reviewer"].get("reminders_sent", "Not recorded")
        history = ctx["selected_reviewer"].get("history", "Not recorded")
        try:
            reminder_count = int(float(reminders))
        except (TypeError, ValueError):
            reminder_count = 0
        history_reliable = isinstance(history, dict) and history.get("completed_prior_reviews", 0) >= 2 and history.get("on_time_rate_percent", 0) >= 80
        history_late = isinstance(history, dict) and history.get("completed_prior_reviews", 0) >= 2 and history.get("on_time_rate_percent", 100) < 50
        if tone == "Collegial":
            subject = f"A quick follow-up on your review of {pid}"
            reliability_line = " We have appreciated your generally dependable contributions in the past." if history_reliable else ""
            body = (f"{greeting}\n\nI hope you are doing well. Thank you again for agreeing to review '{title}'. "
                    f"I wanted to check in because the review deadline was {due}, and our records show it is now {days} day(s) past due.{reliability_line} "
                    f"We appreciate that academic commitments can change, and we would be grateful for a brief update on when you might be able to submit the report. "
                    f"If your availability has changed, please let us know so that we can plan accordingly.{extra}\n\n{close}")
        elif tone == "Direct":
            subject = f"Action requested: overdue review for manuscript {pid}"
            reminder_line = f" This message follows {reminder_count} previous reminder(s)." if reminder_count else ""
            body = (f"{greeting}\n\nThe review of '{title}' (manuscript {pid}) was due on {due} and is currently {days} day(s) overdue.{reminder_line} "
                    f"Please submit the report or reply with a realistic expected submission date. If you are unable to complete the assignment, please confirm so the editor can arrange an alternative reviewer.{extra}\n\n{close}")
        else:
            subject = f"Response requested: outstanding review for manuscript {pid}"
            history_sentence = f" Our records show {reminder_count} reminder(s) have already been sent." if reminder_count else ""
            repeated_delay = " The assignment history also indicates repeated delays." if history_late else ""
            body = (f"{greeting}\n\nWe need to resolve the outstanding review of '{title}' (manuscript {pid}). The deadline of {due} has passed by {days} day(s).{history_sentence}{repeated_delay} "
                    f"Please confirm whether you can complete the review and provide a firm submission date. If we do not hear that you can proceed, the editorial team may need to reassign the review to avoid further delay for the authors.{extra}\n\n{close}")

    elif task == "Invitation follow-up":
        invited = ctx["selected_reviewer"].get("invited_date", "Not recorded")
        if tone == "Collegial":
            subject = f"Following up on our review invitation - {pid}"
            body = (f"{greeting}\n\nI hope all is well. We recently invited you to review '{title}' (manuscript {pid}) on {invited}. "
                    f"I wanted to check whether you might be available to assist us. We understand that schedules are demanding, so please feel free to let us know if this is not a convenient time. "
                    f"A brief reply either way would help us plan the review process.{extra}\n\n{close}")
        elif tone == "Direct":
            subject = f"Response requested: review invitation for manuscript {pid}"
            body = (f"{greeting}\n\nWe are following up on the invitation sent on {invited} to review '{title}' (manuscript {pid}). "
                    f"Please let us know whether you can accept the assignment. If you are unavailable, a decline response will allow us to invite another reviewer promptly.{extra}\n\n{close}")
        else:
            subject = f"Please respond to review invitation - manuscript {pid}"
            body = (f"{greeting}\n\nWe have not yet received a response to our invitation to review '{title}' (manuscript {pid}), sent on {invited}. "
                    f"Please confirm your availability or decline the invitation so that the editorial office can proceed with reviewer recruitment. We may need to approach another reviewer if we cannot confirm your availability.{extra}\n\n{close}")

    elif task == "Progress check":
        due = ctx["selected_reviewer"].get("due_date", "Not recorded")
        if tone == "Collegial":
            subject = f"Checking in on your review of {pid}"
            body = (f"{greeting}\n\nThank you again for taking on the review of '{title}'. I am just checking in to see whether everything is progressing comfortably and whether you anticipate any difficulty with the current deadline of {due}. "
                    f"Please let us know if we can help or if an extension would be useful.{extra}\n\n{close}")
        elif tone == "Direct":
            subject = f"Review progress check - manuscript {pid}"
            body = (f"{greeting}\n\nOur records show that you accepted the review of '{title}' (manuscript {pid}), which is due on {due}. "
                    f"Please confirm whether you expect to submit by the deadline or whether an extension is needed.{extra}\n\n{close}")
        else:
            subject = f"Confirmation requested: review timeline for {pid}"
            body = (f"{greeting}\n\nWe are checking the timeline for your review of '{title}' (manuscript {pid}), due on {due}. "
                    f"Please confirm that you remain able to complete the report by the agreed date. If not, let us know promptly so we can consider the appropriate next step.{extra}\n\n{close}")

    elif task == "Thank reviewer for submitted report":
        subject = f"Thank you for your review of manuscript {pid}"
        if tone == "Collegial":
            body = (f"{greeting}\n\nThank you very much for submitting your review of '{title}'. We appreciate the time and care you have given to the manuscript and the helpful contribution your assessment makes to the editorial process. "
                    f"{('We would be grateful if you could clarify the following point: ' + optional_note.strip()) if optional_note.strip() else 'Your contribution is greatly appreciated.'}\n\n{close}")
        elif tone == "Direct":
            body = (f"{greeting}\n\nThis is to acknowledge receipt of your review of '{title}' (manuscript {pid}). Thank you for submitting the report and supporting the editorial process. "
                    f"{('Please clarify: ' + optional_note.strip()) if optional_note.strip() else 'No further action is required at this stage.'}\n\n{close}")
        else:
            body = (f"{greeting}\n\nWe confirm receipt of your review of '{title}' (manuscript {pid}). Thank you for completing the assignment. "
                    f"{('We do need one clarification before proceeding: ' + optional_note.strip()) if optional_note.strip() else 'No further action is requested.'}\n\n{close}")

    elif task == "Acknowledge decline":
        subject = f"Thank you for responding to our invitation - {pid}"
        if tone == "Collegial":
            body = (f"{greeting}\n\nThank you for letting us know that you are unable to review '{title}' at this time. We completely understand and appreciate your taking the time to respond. We hope there may be an opportunity to work with you on a future submission.{extra}\n\n{close}")
        elif tone == "Direct":
            body = (f"{greeting}\n\nThank you for responding to the invitation to review '{title}' (manuscript {pid}). We have recorded that you are unavailable and will proceed with reviewer recruitment.{extra}\n\n{close}")
        else:
            body = (f"{greeting}\n\nWe acknowledge your decision to decline the review invitation for '{title}' (manuscript {pid}). Thank you for confirming your availability so that the editorial process can move forward without further follow-up.{extra}\n\n{close}")

    elif task in {"Reviewer recruitment update", "General AE status update"}:
        inv = ctx["paper"]["invitation_counts"]
        target = ctx["paper"]["target_review_count"]
        if task == "Reviewer recruitment update":
            if tone == "Collegial":
                subject = f"A quick update on reviewer recruitment - {pid}"
                body = (f"{greeting}\n\nI hope you are well. I wanted to check in on reviewer recruitment for '{title}'. The current record shows {inv['invited']} invitation(s), including {inv['accepted']} accepted, {inv['declined']} declined and {inv['pending']} awaiting a response. "
                        f"The target is {target if target is not None else 'not recorded'} review(s). Could you let us know how recruitment is progressing and whether additional invitations or support would be helpful?{extra}\n\n{close}")
            elif tone == "Direct":
                subject = f"Reviewer recruitment update required - manuscript {pid}"
                body = (f"{greeting}\n\nFor '{title}' (manuscript {pid}), {inv['invited']} invitation(s) have been issued: {inv['accepted']} accepted, {inv['declined']} declined and {inv['pending']} pending. The target is {target if target is not None else 'not recorded'} review(s). "
                        f"Please confirm the additional invitations you will issue or provide an update on recruitment difficulties.{extra}\n\n{close}")
            else:
                subject = f"Action needed: reviewer recruitment for {pid}"
                body = (f"{greeting}\n\nReviewer recruitment for '{title}' (manuscript {pid}) needs attention. The current panel has {inv['accepted']} accepted invitation(s), {inv['declined']} decline(s) and {inv['pending']} outstanding response(s), against a target of {target if target is not None else 'not recorded'}. "
                        f"Please outline the next invitations you will send or identify the obstacle preventing recruitment so that we can agree on an immediate plan.{extra}\n\n{close}")
        else:
            subject = f"Editorial status update requested - manuscript {pid}"
            body = (f"{greeting}\n\nCould you please provide a brief update on '{title}' (manuscript {pid})? The current stage is {paper['stage']}, with {paper['submitted_reviews']} submitted review(s) and {paper['accepted_reviews_pending']} accepted review(s) still pending. "
                    f"Please let us know the next action you recommend and whether any support is needed from the editorial office.{extra}\n\n{close}")

    elif task == "Additional reviewer / disagreement":
        results = ctx["paper"]["review_results"]
        dist = ", ".join(f"{k}: {v}" for k, v in results["recommendation_distribution"].items()) or "not recorded"
        coverage_gap = ctx["paper"]["coverage_gap"]
        reason = "review coverage is below the recorded target" if coverage_gap > 0 else "the current reports show differing recommendations or assessments"
        if tone == "Collegial":
            subject = f"Your view on review coverage for {pid}"
            body = (f"{greeting}\n\nI would appreciate your view on whether '{title}' would benefit from another independent assessment. We currently have {results['completed_reviews']} submitted review(s), with recommendations recorded as {dist}. "
                    f"The review coverage gap is {coverage_gap if coverage_gap > 0 else 'not indicated by the recorded target'}. Given that {reason}, could you consider whether another reviewer would add useful expertise, or whether the existing reports provide enough information for your editorial judgment?{extra}\n\n{close}")
        elif tone == "Direct":
            subject = f"Please assess need for an additional reviewer - {pid}"
            body = (f"{greeting}\n\n'{title}' has {results['completed_reviews']} submitted review(s). Recommendation distribution: {dist}. Recorded coverage gap: {coverage_gap}. "
                    f"Please decide whether the manuscript needs another independent review to address a coverage gap or unresolved disagreement, or whether you can proceed using the reports already received. Scores alone should not determine this decision.{extra}\n\n{close}")
        else:
            subject = f"Decision required: additional review for manuscript {pid}"
            body = (f"{greeting}\n\nWe need to resolve whether the current review record for '{title}' is sufficient to support an editorial recommendation. There are {results['completed_reviews']} submitted review(s), with recommendations {dist}, and a recorded coverage gap of {coverage_gap}. "
                    f"Please confirm whether you will invite an additional independent reviewer and, if so, what expertise is needed; alternatively, confirm that the existing reports are sufficient for your assessment.{extra}\n\n{close}")

    elif task == "AE recommendation reminder":
        results = ctx["paper"]["review_results"]
        dist = ", ".join(f"{k}: {v}" for k, v in results["recommendation_distribution"].items()) or "not recorded"
        days = ctx["paper"].get("days_since_all_reviews_received")
        days_text = f"{days} day(s) ago" if days is not None else "date not recorded"
        if tone == "Collegial":
            subject = f"Checking in on your recommendation for {pid}"
            body = (f"{greeting}\n\nI hope you are well. I wanted to check in on '{title}'. The required reviews appear to be available, with recommendations recorded as {dist}; the review packet was completed {days_text}. "
                    f"When you have had a chance to consider the reports, could you share your recommendation or let us know if any issue remains to be resolved? We appreciate the care involved in reaching a considered decision.{extra}\n\n{close}")
        elif tone == "Direct":
            subject = f"AE recommendation requested - manuscript {pid}"
            body = (f"{greeting}\n\nThe review packet for '{title}' (manuscript {pid}) is available. It contains {results['completed_reviews']} submitted review(s), with recommendations: {dist}. The record indicates the reviews were available {days_text}. "
                    f"Please submit your independent recommendation or identify any outstanding issue preventing completion.{extra}\n\n{close}")
        else:
            subject = f"Action required: pending AE recommendation for {pid}"
            body = (f"{greeting}\n\nThe recommendation for '{title}' remains outstanding despite the availability of {results['completed_reviews']} review(s) ({dist}). The review packet was completed {days_text}. "
                    f"Please provide your recommendation or send a clear update on the issue preventing a decision so that the manuscript does not remain stalled. The editorial judgment is, of course, yours.{extra}\n\n{close}")

    elif task in {"Replacement reviewer invitation", "Adjudicating reviewer invitation"}:
        candidate = ctx["candidate"]
        candidate_name = _clean(
            candidate.get("Name")
            or candidate.get("name")
            or candidate.get("ReviewerID")
            or ctx.get("recipient_name")
            or "Prospective Reviewer"
        )
        if task == "Replacement reviewer invitation":
            if tone == "Collegial":
                subject = f"Invitation to review a manuscript for our journal"
                body = (f"Dear {candidate_name},\n\nI hope this message finds you well. We are seeking an expert to review '{title}' (manuscript {pid}), and your expertise appears relevant to the subject. We would be delighted if you were able to provide an independent assessment. "
                        f"Please let us know whether you might be available; we completely understand if your current commitments do not permit it.{extra}\n\n{close}")
            elif tone == "Direct":
                subject = f"Review invitation: manuscript {pid}"
                body = (f"Dear {candidate_name},\n\nWe invite you to review '{title}' (manuscript {pid}). Please confirm whether you can accept the assignment. If available, the editorial office will provide the review materials and deadline. If you are unable to participate, please decline so that we can approach another expert.{extra}\n\n{close}")
            else:
                subject = f"Response requested: review invitation for manuscript {pid}"
                body = (f"Dear {candidate_name},\n\nThe journal requires an additional independent review of '{title}' (manuscript {pid}), and we would like to invite you to undertake it. Please confirm your availability promptly so that the editorial process can proceed. If you cannot take on the assignment, a clear decline would be appreciated.{extra}\n\n{close}")
        else:
            if tone == "Collegial":
                subject = f"Invitation for an independent assessment - manuscript {pid}"
                body = (f"Dear {candidate_name},\n\nWe would value your independent perspective on '{title}' (manuscript {pid}). The reports received so far differ in their assessments, and we are seeking an additional expert view to help the editor evaluate the points that remain unresolved. Would you be available to provide an assessment?{extra}\n\n{close}")
            elif tone == "Direct":
                subject = f"Adjudicating review invitation - manuscript {pid}"
                body = (f"Dear {candidate_name},\n\nWe invite you to provide an independent assessment of '{title}' (manuscript {pid}). The existing reports differ in their overall evaluation. Your review would help the editor assess the disagreement and determine whether the concerns can be reconciled. Please confirm your availability.{extra}\n\n{close}")
            else:
                subject = f"Independent assessment requested: manuscript {pid}"
                body = (f"Dear {candidate_name},\n\nAn unresolved difference in the current assessments of '{title}' (manuscript {pid}) is preventing the editorial team from reaching a well-supported view. We are therefore seeking an independent adjudicating assessment. Please confirm whether you can undertake this review; if not, please let us know promptly so another expert can be approached.{extra}\n\n{close}")
    else:
        subject = f"Editorial correspondence regarding manuscript {pid}"
        body = f"{greeting}\n\nThis is a draft concerning '{title}' (manuscript {pid}).{extra}\n\n{close}"
    return subject, body


# ---------------------------------------------------------------------------
# Context creation and optional LLM generation.
# ---------------------------------------------------------------------------
def _make_context(task, tone, paper_context, assignment_row, selected_record,
                  candidate, reviewers, assignments, snapshot, optional_note,
                  include_review_summary):
    ctx = {
        "task": task,
        "tone": tone,
        "paper": dict(paper_context),
        "recipient_name": "Editorial Office",
        "recipient_role": "Associate Editor",
        "selected_reviewer": {},
        "candidate": candidate or {},
        "optional_note": optional_note,
    }
    if selected_record is not None:
        rid = selected_record["ReviewerID"]
        ctx["recipient_name"] = selected_record["Reviewer"]
        ctx["recipient_role"] = "Reviewer"
        history = _reviewer_history(assignments, rid, selected_record["AssignmentID"], snapshot)
        ctx["selected_reviewer"] = {
            "reviewer_id": rid,
            "reviewer_name": selected_record["Reviewer"],
            "email": selected_record["Email"],
            "status": selected_record["Status"],
            "invited_date": selected_record["Invited"],
            "accepted_date": selected_record["Accepted"],
            "due_date": selected_record["Due"],
            "submitted_date": selected_record["Submitted"],
            "days_overdue": _safe_int(selected_record.get("Days overdue"), 0),
            "reminders_sent": _clean(_row_value(assignment_row, "NumRemindersSent", "ReminderCount", "RemindersSent")),
            "last_reminder_date": _safe_date(_row_value(assignment_row, "DateLastReminderSent", "LastReminderDate")),
            "extension_requested": _clean(_row_value(assignment_row, "ExtensionRequested", "HasExtensionRequest")),
            "history": history,
        }
    elif candidate:
        ctx["recipient_name"] = candidate.get("name", candidate.get("reviewer_id", "Prospective reviewer"))
        ctx["recipient_role"] = "Prospective reviewer"
    if not include_review_summary:
        ctx["paper"]["review_results"] = {
            "completed_reviews": paper_context["review_results"]["completed_reviews"],
            "recommendation_distribution": paper_context["review_results"]["recommendation_distribution"],
            "score_range": paper_context["review_results"]["score_range"],
            "reviewer_concerns": [],
        }
    return ctx


def _reviewer_history(assignments, reviewer_id, assignment_id, snapshot):
    rid_col = _find_col(assignments, "ReviewerID", "Reviewer_ID")
    if rid_col is None:
        return "Not recorded"
    history = assignments[assignments[rid_col].astype(str) == str(reviewer_id)].copy()
    aid_col = _find_col(history, "AssignmentID", "Assignment_ID")
    if aid_col:
        history = history[history[aid_col].astype(str) != str(assignment_id)]
    due_col = _find_col(history, "DateReviewDue", "ReviewDueDate", "DueDate")
    submitted_col = _find_col(history, "DateReviewSubmitted", "ReviewSubmittedAt", "DateSubmitted")
    if not due_col or not submitted_col:
        return "Not enough recorded history"
    due = pd.to_datetime(history[due_col], errors="coerce")
    submitted = pd.to_datetime(history[submitted_col], errors="coerce")
    valid = due.notna() & submitted.notna() & (submitted <= snapshot)
    if not valid.any():
        return "No completed historical assignments"
    lateness = (submitted[valid] - due[valid]).dt.total_seconds() / 86400
    return {
        "completed_prior_reviews": int(valid.sum()),
        "on_time_rate_percent": round(float((lateness <= 0).mean() * 100), 1),
        "average_days_late": round(float(lateness.clip(lower=0).mean()), 1),
    }


def _generate_with_ai(ctx):
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        try:
            api_key = str(st.secrets.get("OPENAI_API_KEY", "")).strip()
        except Exception:
            api_key = ""
    if not api_key:
        return None, "No API key configured; using local contextual draft."
    try:
        from openai import OpenAI
        model = os.environ.get("OPENAI_EMAIL_MODEL", "gpt-6-luna")
        request = {
            "task_specific_instructions": TASK_STRATEGIES[ctx["task"]],
            "tone_instructions": TONE_STRATEGIES[ctx["tone"]],
            "editorial_snapshot": ctx,
            "requirements": [
                "Write a real, natural email, not a form letter or generic template.",
                "Use concrete facts only where available and relevant.",
                "Do not invent due dates, deadlines, previous reminders, or history.",
                "Adapt structure and vocabulary substantially to the selected tone.",
                "For Associate Editor recipients, identify each relevant reviewer by recorded name or ID, with their status, due/submission dates and overdue days. Do not replace known identities with only counts.",
                "For reviewer recipients, personalize using their own assignment, deadline, verified reminders and available history. Keep all other reviewer identities and report contents confidential.",
                "Use paragraph breaks; a short reviewer-status list is welcome in editor-facing emails. Be specific rather than generic; length may be 150-300 words or longer when needed.",
                "Never report future events as completed, or invent any missing deadline.",
                "Follow recipient_specific_instruction when provided; it overrides generic task wording.",
                "Do not reveal reviewer identities in an adjudicator invitation.",
                "Preserve the AE's independent editorial judgment.",
                "Return JSON with subject and body only.",
            ],
        }
        response = OpenAI(api_key=api_key).responses.create(
            model=model,
            instructions=SYSTEM_PROMPT,
            input=json.dumps(request, ensure_ascii=False, default=str),
            max_output_tokens=1800,
        )
        raw = response.output_text.strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I)
        match = re.search(r"\{.*\}", raw, flags=re.S)
        result = json.loads(match.group(0) if match else raw)
        subject = _clean(result.get("subject"), "").strip()
        body = _clean(result.get("body"), "").strip()
        if not subject or not body:
            raise ValueError("Model did not return both subject and body")
        return {"subject": subject, "body": body}, f"AI-generated with {model}"
    except Exception as exc:
        return None, f"AI unavailable ({str(exc)[:160]}); using local contextual draft."


def _candidate_reviewers(reviewers, assignments, paper_id, snapshot):
    rid_col = _find_col(reviewers, "ReviewerID", "Reviewer_ID")
    if rid_col is None:
        return pd.DataFrame()
    already = set(_paper_rows(assignments, paper_id)[_find_col(assignments, "ReviewerID", "Reviewer_ID")].astype(str)) if _find_col(assignments, "ReviewerID", "Reviewer_ID") else set()
    rows = []
    for _, reviewer in reviewers.iterrows():
        rid = str(reviewer[rid_col])
        if rid in already:
            continue
        name = _clean(_row_value(reviewer, "ReviewerName", "FullName", "Name", "DisplayName"), rid)
        email = _clean(_row_value(reviewer, "Email", "ReviewerEmail", "EmailAddress"), "")
        persona = _clean(_row_value(reviewer, "ReviewerPersona", "Persona", "ReviewerType"), "")
        workload = _row_value(reviewer, "ActiveWorkload", "CurrentWorkload", "ActiveAssignments", "Workload")
        if workload is None:
            # Estimate workload from accepted assignments not yet submitted as of snapshot.
            all_for_reviewer = assignments[assignments[_find_col(assignments, "ReviewerID", "Reviewer_ID")].astype(str) == rid] if _find_col(assignments, "ReviewerID", "Reviewer_ID") else assignments.iloc[:0]
            workload = 0
            for _, ar in all_for_reviewer.iterrows():
                status, _ = _assignment_status(ar, snapshot)
                if status in {"Overdue", "Accepted - not due", "Accepted - due date missing"}:
                    workload += 1
        try:
            workload = int(float(workload))
        except (TypeError, ValueError):
            workload = 99
        rows.append({"ReviewerID": rid, "Name": name, "Email": email, "Persona": persona, "Active workload": workload})
    result = pd.DataFrame(rows)
    return result.sort_values(["Active workload", "ReviewerID"]) if not result.empty else result


def _default_task_for_status(status):
    return {
        "Overdue": "Overdue review reminder",
        "Invitation Pending": "Invitation follow-up",
        "Invitation scheduled": "Invitation follow-up",
        "Accepted - not due": "Progress check",
        "Submitted": "Thank reviewer for submitted report",
        "Declined": "Acknowledge decline",
        "No Response": "Invitation follow-up",
    }.get(status, "Progress check")


# ---------------------------------------------------------------------------
# Streamlit interface.
# ---------------------------------------------------------------------------
def render_paper_first_email_assistant(
    papers: pd.DataFrame,
    assignments: pd.DataFrame,
    reviews: pd.DataFrame,
    reviewers: pd.DataFrame,
    snapshot,
    messages_file=None,
):
    """Render the paper-first Communications workflow. Drafts only; never sends."""
    if not isinstance(papers, pd.DataFrame) or papers.empty:
        st.warning("No paper records are available.")
        return
    if not isinstance(assignments, pd.DataFrame):
        assignments = pd.DataFrame()
    if not isinstance(reviews, pd.DataFrame):
        reviews = pd.DataFrame()
    if not isinstance(reviewers, pd.DataFrame):
        reviewers = pd.DataFrame()

    asof = _asof(snapshot)
    st.markdown("#### Editorial email assistant")
    st.caption("Paper-first editorial email assistant. Select a manuscript, inspect its reviewer panel, and draft the appropriate communication.")
    st.info(
        "Mock email workspace - drafts can be edited and saved locally. "
        "No email is sent."
    )
    pid_col = _find_col(papers, "PaperID", "Paper_ID", "ManuscriptID", "Manuscript_ID")
    title_col = _find_col(papers, "PaperTitle", "Title", "ManuscriptTitle")
    if pid_col is None:
        st.error("The papers dataframe needs a PaperID column.")
        return

    paper_options = []
    paper_lookup = {}
    for _, p in papers.iterrows():
        pid = _paper_id(p[pid_col])
        title = _clean(p[title_col], "Untitled manuscript") if title_col else "Untitled manuscript"
        label = f"{pid} - {title}"
        # Keep labels unique if duplicate titles/IDs appear.
        if label in paper_lookup:
            label = f"{label} ({len(paper_options) + 1})"
        paper_options.append(label)
        paper_lookup[label] = p

    if len(paper_options) == 1:
        selected_label = paper_options[0]
    else:
        selected_label = st.selectbox("Select active manuscript", paper_options, key="paper_first_active_manuscript")
    paper = paper_lookup[selected_label]
    paper_id = _row_value(paper, "PaperID", "Paper_ID", "ManuscriptID")
    paper_assignments = _paper_rows(assignments, paper_id)
    review_rows = _review_records(reviews, paper_id, asof, paper_assignments)
    assignment_view = _build_assignment_view(paper_assignments, review_rows, reviewers, asof)
    context = _paper_context(paper, assignment_view, review_rows, asof)

    st.markdown(f"### {context['paper_title']}")
    st.caption(f"Paper {context['paper_id']} | As of {asof.strftime('%d %b %Y')} | Stage: {context['stage']}")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Submitted", context["submitted_reviews"])
    m2.metric("Overdue", int((assignment_view["Status"] == "Overdue").sum()) if not assignment_view.empty else 0)
    m3.metric("Declined", context["declined_invitations"])
    m4.metric("No response", context["no_response_invitations"])
    m5.metric("Invitation pending", context["invitations_pending"])
    m6.metric("Accepted, pending", context["accepted_reviews_pending"])

    recommendation, reason = _system_recommendation(context)
    st.info(f"**System suggestion:** {recommendation}\n\n**Why:** {reason}")

    st.markdown("#### Reviewer panel")
    if assignment_view.empty:
        st.warning("No reviewer assignments are recorded for this manuscript.")
    else:
        display_cols = ["ReviewerID", "Reviewer", "Status", "Invited", "Accepted", "Due", "Submitted", "Days overdue", "Recommendation", "Score", "Persona"]
        st.dataframe(assignment_view[display_cols], use_container_width=True, hide_index=True)

        # Reviewer-level selection is deliberately tied to this selected paper.
        reviewer_choices = {}
        for _, rec in assignment_view.iterrows():
            option = (
                f"{rec['ReviewerID']} - {rec['Reviewer']} | "
                f"{rec['Status']} | Due: {rec['Due']} | "
                f"{rec['AssignmentID']}"
            )
            reviewer_choices[option] = rec
        selected_reviewer_label = st.selectbox(
            "Select a reviewer from this paper",
            list(reviewer_choices),
            key=f"paper_first_reviewer_{_paper_id(paper_id)}",
        )
        selected_reviewer = reviewer_choices[selected_reviewer_label]
    
    st.divider()
    st.markdown("#### What would you like to do for this paper?")
    action_options = ["Contact a reviewer", "Contact the Associate Editor", "Invite a replacement reviewer", "Invite an adjudicating reviewer"]
    suggested_action = {
        "Invite replacement reviewer": "Invite a replacement reviewer",
        "Consider adjudicating reviewer": "Invite an adjudicating reviewer",
        "Follow up with overdue reviewer": "Contact a reviewer",
        "Request AE recommendation": "Contact the Associate Editor",
        "Ask AE to recruit / complete reviews": "Contact the Associate Editor",
    }.get(recommendation, "Contact a reviewer")
    action = st.radio(
        "Communication action", action_options, horizontal=True,
        index=action_options.index(suggested_action),
        key=f"paper_first_action_{_paper_id(paper_id)}",
    )

    assignment_row = None
    selected_record = None
    candidate = None
    task = None
    recipient_name = ""
    recipient_email = ""
    recipient_role = ""
    default_cc = ""

    if action == "Contact a reviewer":
        if assignment_view.empty:
            st.warning("There are no assigned reviewers to contact. Choose an AE or reviewer-invitation action instead.")
            return
        selected_reviewer = reviewer_choices[selected_reviewer_label]
        assignment_row = paper_assignments.loc[selected_reviewer["_index"]]
        selected_record = selected_reviewer.to_dict()
        suggested_task = _default_task_for_status(selected_record["Status"])
        available_tasks = [
            "Overdue review reminder", "Invitation follow-up", "Progress check",
            "Thank reviewer for submitted report", "Acknowledge decline",
        ]
        task = st.selectbox("Message purpose", available_tasks, index=available_tasks.index(suggested_task), key=f"paper_first_reviewer_task_{_paper_id(paper_id)}")
        recipient_name, recipient_email, _ = _reviewer_label(reviewers, selected_record["ReviewerID"])
        recipient_role = "Reviewer"
        default_cc = context["AE_id"]
        if selected_record["Status"] == "Submitted" and task in {"Overdue review reminder", "Invitation follow-up", "Progress check"}:
            st.warning("This reviewer has already submitted. Consider a thank-you or clarification message instead of a reminder.")
        if selected_record["Status"] == "Declined" and task != "Acknowledge decline":
            st.warning("This reviewer declined the invitation. Do not ask them to complete the review; an acknowledgement is the appropriate message.")

    elif action == "Contact the Associate Editor":
        ae_col = _find_col(papers, "HandlingAssociateEditorID", "AssociateEditorID", "AE_ID", "HandlingAEID")
        ae_id = _clean(paper[ae_col], "Associate Editor") if ae_col else "Associate Editor"
        recipient_name = ae_id
        recipient_email = _clean(_row_value(paper, "AEEmail", "AssociateEditorEmail"), "")
        recipient_role = "Associate Editor"
        default_cc = context["EIC_id"]
        task_options = ["Reviewer recruitment update", "Additional reviewer / disagreement", "AE recommendation reminder", "General AE status update"]
        suggested_ae_task = {
            "Request AE recommendation": "AE recommendation reminder",
            "Consider adjudicating reviewer": "Additional reviewer / disagreement",
            "Ask AE to recruit / complete reviews": "Reviewer recruitment update",
            "Invite replacement reviewer": "Reviewer recruitment update",
        }.get(recommendation, "General AE status update")
        task = st.selectbox(
            "Message purpose", task_options,
            index=task_options.index(suggested_ae_task),
            key=f"paper_first_ae_task_{_paper_id(paper_id)}",
        )
        if task == "AE recommendation reminder" and "waiting: ae recommendation" not in context["stage"].casefold():
            st.caption("The current stage is not marked as waiting for an AE recommendation. You can still draft a general status request if appropriate.")

    else:
        candidates = _candidate_reviewers(reviewers, assignments, paper_id, asof)
        if candidates.empty:
            st.warning("No unassigned reviewer candidates were found in the reviewer dataset.")
            return
        candidate_options = {}
        for _, r in candidates.iterrows():
            label = (
                f"{r['ReviewerID']} | "
                f"{r['Persona']} | "
                f"Active workload: {r['Active workload']}"
            )
        candidate_options[label] = r.to_dict()
        # Candidates are ordered by lowest active workload; the first is the default suggestion.
        first_candidate = next(iter(candidate_options))
        st.caption(f"Suggested first: {first_candidate} (lowest recorded active workload among unassigned candidates).")
        chosen_candidate = st.selectbox("Select prospective reviewer", list(candidate_options), key=f"paper_first_candidate_{_paper_id(paper_id)}")
        candidate = candidate_options[chosen_candidate]
        recipient_name = candidate["Name"]
        recipient_email = candidate["Email"]
        recipient_role = "Prospective reviewer"
        default_cc = context["EIC_id"]
        task = "Replacement reviewer invitation" if action == "Invite a replacement reviewer" else "Adjudicating reviewer invitation"
        if action == "Invite a replacement reviewer":
            st.caption("Use this when an invitation was declined, a reviewer withdrew, or the panel needs another reviewer to reach its target.")
        else:
            st.caption("Use this when submitted reports materially disagree or an unresolved issue needs an independent assessment.")

    if not task:
        return

    st.divider()
    st.markdown("#### Compose email")
    tone = st.selectbox(
        "Communication tone",
        ["Collegial", "Direct", "Firm"],
        format_func=lambda x: f"{x} - {TONE_DESCRIPTIONS[x]}",
        key=f"paper_first_tone_{_paper_id(paper_id)}",
    )
    optional_note = st.text_area(
        "Optional note from the EIC",
        placeholder="e.g., acknowledge the extension request, ask for confirmation by Friday, or mention a specific point requiring clarification",
        height=80,
        key=f"paper_first_note_{_paper_id(paper_id)}",
    )
    include_summary = st.checkbox("Include relevant review summaries in the AI context", value=True, key=f"paper_first_include_reviews_{_paper_id(paper_id)}")

    # Add summary and invitation counts to the shared context.
    invitation_counts = {
        "invited": int((assignment_view["Status"] != "Invitation scheduled").sum()) if not assignment_view.empty else 0,
        "accepted": int((assignment_view["Status"].isin(["Overdue", "Accepted - not due", "Accepted - due date missing", "Submitted"])).sum()) if not assignment_view.empty else 0,
        "declined": context["declined_invitations"],
        "pending": context["invitations_pending"],
        "no_response": context["no_response_invitations"],
    }
    context["invitation_counts"] = invitation_counts
    target = context["target_review_count"]
    context["coverage_gap"] = max(0, target - context["submitted_reviews"] - context["accepted_reviews_pending"]) if isinstance(target, int) else 0
    if not include_summary:
        context["review_results"]["reviewer_concerns"] = []

    draft_context = _make_context(
        task=task, tone=tone, paper_context=context, assignment_row=assignment_row,
        selected_record=selected_record, candidate=candidate, reviewers=reviewers,
        assignments=assignments, snapshot=asof, optional_note=optional_note,
        include_review_summary=include_summary,
    )
    # Make sure selected action's recipient fields are explicit in the model context.
    draft_context["recipient_name"] = recipient_name or draft_context["recipient_name"]
    draft_context["recipient_email"] = recipient_email
    draft_context["recipient_role"] = recipient_role
    if selected_record is not None:
        draft_context["selected_reviewer"]["assignment_id"] = selected_record["AssignmentID"]
    draft_context = enrich_context(
        draft_context, paper_assignments, reviewers, asof,
        review_rows=review_rows, include_summary=include_summary,
    )
    draft_context = prepare_message_context(draft_context)
    validation_error = validate_draft_context(draft_context)
    if validation_error:
        st.warning(validation_error)
        return

    with st.expander("Editorial facts used to personalize this draft"):
        st.json(draft_context)

    signature = "|".join([
        _paper_id(paper_id), action, task, str(draft_context.get("recipient_name")),
        tone, str(asof.date()), optional_note, str(include_summary),
        str(selected_record.get("AssignmentID", "") if selected_record else ""),
        str(candidate.get("ReviewerID", "") if candidate else ""),
    ])
    if st.button("Generate email draft", type="primary", use_container_width=True, key=f"paper_first_generate_{_paper_id(paper_id)}"):
        result, generation_note = _generate_with_ai(draft_context)
        if result is None:
            subject, body = rich_local_draft(draft_context)
        else:
            subject, body = result["subject"], result["body"]
            subject, body, context_fallback = finalize_rich_draft(subject, body, draft_context)
            if context_fallback:
                generation_note = "Local contextual draft (AI omitted verified details)."
        draft_id = uuid.uuid4().hex[:10]
        st.session_state["paper_first_current_draft"] = {
            "id": draft_id,
            "signature": signature,
            "subject": subject,
            "body": body,
            "generation_note": generation_note,
            "context": draft_context,
            "task": task,
            "tone": tone,
            "action": action,
            "paper_id": _paper_id(paper_id),
            "paper_title": context["paper_title"],
            "recipient_name": recipient_name,
            "recipient_email": recipient_email,
            "recipient_role": recipient_role,
            "default_cc": default_cc,
        }

    draft = st.session_state.get("paper_first_current_draft")
    if not draft:
        st.caption("Choose the recipient and purpose, then generate a draft.")
        return
    if draft.get("signature") != signature:
        st.warning("Your paper, recipient, purpose, tone or note has changed. Generate a fresh draft before saving.")
        return

    st.markdown("#### Editable draft")
    st.text_input("From", value="Editor-in-Chief / Editorial Office", disabled=True, key=f"paper_first_from_{draft['id']}")
    to_display = f"{draft['recipient_name']} <{draft['recipient_email']}>" if draft.get("recipient_email") else f"{draft['recipient_name']} ({draft['recipient_role']})"
    st.text_input("To", value=to_display, disabled=True, key=f"paper_first_to_{draft['id']}")
    cc = st.text_input("CC", value=draft.get("default_cc", ""), key=f"paper_first_cc_{draft['id']}")
    subject = st.text_input("Subject", value=draft["subject"], key=f"paper_first_subject_{draft['id']}")
    body = st.text_area("Email body", value=draft["body"], height=340, key=f"paper_first_body_{draft['id']}")
    st.caption(draft.get("generation_note", "Draft generated locally."))

    if st.button("Save edited draft", type="secondary", key=f"paper_first_save_{draft['id']}"):
        out_path = Path(messages_file) if messages_file else Path("Messages.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "MessageID": f"MSG-{draft['id']}",
            "CreatedAt": pd.Timestamp.now().isoformat(),
            "PaperID": draft["paper_id"],
            "PaperTitle": draft["paper_title"],
            "Action": draft["action"],
            "Scenario": draft["task"],
            "RecipientRole": draft["recipient_role"],
            "RecipientName": draft["recipient_name"],
            "RecipientEmail": draft["recipient_email"],
            "CC": cc,
            "Tone": draft["tone"],
            "Subject": subject,
            "Body": body,
            "GenerationNote": draft.get("generation_note", ""),
            "Status": "Draft only - not sent",
        }
        save_draft_csv(out_path, row)
        st.success(f"Draft saved to {out_path}. No email was sent.")



