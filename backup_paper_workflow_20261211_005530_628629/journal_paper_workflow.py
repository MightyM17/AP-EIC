"""Paper navigation and recipient-aware email context. No sending or dataset edits."""
import re
import numpy as np
import pandas as pd

def paper_key(value):
    return re.sub(r"\.0$", "", str(value).strip())

def request_paper(st, paper_id):
    # The navigation widget is already instantiated; defer changes until rerun.
    st.session_state["_journal_open_paper"] = paper_key(paper_id)
    st.session_state["_journal_scatter_epoch"] = int(st.session_state.get("_journal_scatter_epoch", 0)) + 1
    st.rerun()

def apply_pending_navigation(st):
    if st.session_state.get("_journal_open_paper") is not None:
        st.session_state["unified_nav"] = "Paper POV"

def apply_pending_paper(st, options):
    requested = st.session_state.pop("_journal_open_paper", None)
    if requested is not None:
        match = next((label for label, pid in options.items() if paper_key(pid) == paper_key(requested)), None)
        if match is not None:
            st.session_state["paper_pov_select"] = match
        else:
            st.warning("The selected manuscript is not available at this snapshot.")

def selected_paper_id(state, fig):
    selection = state.get("selection", {}) if isinstance(state, dict) else getattr(state, "selection", {})
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", [])
    if not points:
        return None
    item = points[-1]
    get = item.get if hasattr(item, "get") else lambda k, d=None: getattr(item, k, d)
    custom = get("customdata")
    if isinstance(custom, (list, tuple, np.ndarray)) and len(custom):
        return paper_key(custom[0])
    try:
        trace = fig.data[int(get("curve_number", 0))]
        idx = int(get("point_index", get("point_number", 0)))
        return paper_key(trace.customdata[idx][0])
    except (TypeError, IndexError, ValueError, AttributeError):
        return None

def _date(value):
    try:
        dt = pd.to_datetime(value, errors="coerce", utc=True)
        return dt.tz_convert(None) if pd.notna(dt) else pd.NaT
    except (ValueError, TypeError, AttributeError):
        return pd.NaT

def _text(value, default=""):
    if value is None or pd.isna(value):
        return default
    s = str(value).strip()
    return s if s.lower() not in {"nan", "nat", "none", ""} else default

def _date_label(dt):
    return dt.strftime("%d %b %Y") if pd.notna(dt) else None

def reviewer_panel(assignments, reviewers, snapshot):
    """Only known events as of snapshot; never use eventual invitation outcomes prematurely."""
    snap = _date(snapshot)
    names = {}
    if "ReviewerID" in reviewers:
        for _, row in reviewers.iterrows():
            rid = paper_key(row["ReviewerID"])
            names[rid] = next((_text(row.get(c)) for c in ("ReviewerName","FullName","Name","DisplayName") if _text(row.get(c))), rid)
    result = []
    for _, row in assignments.iterrows():
        rid = paper_key(row.get("ReviewerID", ""))
        invite = _date(row.get("DateReviewerInvited"))
        accept = _date(row.get("DateInvitationAccepted"))
        due = _date(row.get("DateReviewDue"))
        done = _date(row.get("DateReviewSubmitted"))
        resolved = _date(row.get("DateInvitationResolved"))
        terminal = _date(row.get("DateNoResponseTerminal"))
        outcome = _text(row.get("InviteOutcome")).lower().replace(" ", "_")
        if pd.isna(invite) or invite > snap:
            continue
        if pd.notna(done) and invite <= done <= snap:
            status = "Submitted"
        elif outcome in {"decline","declined"} and pd.notna(resolved) and invite <= resolved <= snap:
            status = "Declined"
        elif outcome in {"no_response","noresponse"} and pd.notna(terminal if pd.notna(terminal) else resolved) and invite <= (terminal if pd.notna(terminal) else resolved) <= snap:
            status = "No response"
        elif pd.notna(accept) and invite <= accept <= snap:
            if pd.isna(due) or due < accept:
                status = "Accepted - deadline missing or invalid"
                due = pd.NaT
            elif due.normalize() < snap.normalize():
                status = "Overdue"
            else:
                status = "Accepted - review pending"
        else:
            status = "Invitation pending"
        rec = {"reviewer_id": rid, "name": names.get(rid, rid),
               "assignment_id": _text(row.get("AssignmentID")),
               "status": status, "invited": _date_label(invite)}
        if pd.notna(accept) and invite <= accept <= snap:
            rec["accepted"] = _date_label(accept)
        if status in {"Overdue","Accepted - review pending","Submitted"} and pd.notna(due):
            rec["due"] = _date_label(due)
        if status == "Overdue":
            rec["days_overdue"] = int((snap.normalize()-due.normalize()).days)
        if status == "Submitted":
            rec["submitted"] = _date_label(done)
        if status == "Declined":
            rec["resolved"] = _date_label(resolved)
        if status == "No response":
            rec["resolved"] = _date_label(terminal if pd.notna(terminal) else resolved)
        reminder = _date(row.get("DateLastReminderSent"))
        first = _date(row.get("DateFirstReminderSent"))
        if pd.notna(reminder) and invite <= reminder <= snap:
            rec["last_reminder"] = _date_label(reminder)
            try:
                rec["reminders_sent"] = max(0,int(float(row.get("NumRemindersSent"))))
            except (TypeError,ValueError,OverflowError):
                pass
        elif pd.notna(first) and invite <= first <= snap:
            rec["first_reminder"] = _date_label(first)
        result.append(rec)
    return result

def enrich_context(ctx, paper_assignments, reviewers, snapshot):
    """Give editor recipients named assignment details; keep other reviewers anonymous externally."""
    panel = reviewer_panel(paper_assignments, reviewers, snapshot)
    paper = ctx["paper"]
    internal = ctx.get("recipient_role") == "Associate Editor"
    selected = ctx.get("selected_reviewer") or {}
    own = next((r for r in panel if r["assignment_id"] and r["assignment_id"] == selected.get("assignment_id")), None)
    if own is None and not selected.get("assignment_id"):
        own = next((r for r in panel if r["reviewer_id"] == str(selected.get("reviewer_id",""))), None)
    counts = {status: sum(r["status"] == status for r in panel) for status in
              ["Submitted","Overdue","Accepted - review pending","Accepted - deadline missing or invalid","Declined","No response","Invitation pending"]}
    paper["submitted_reviews"] = counts["Submitted"]
    paper["accepted_reviews_pending"] = counts["Overdue"] + counts["Accepted - review pending"] + counts["Accepted - deadline missing or invalid"]
    paper["declined_invitations"] = counts["Declined"]
    paper["no_response_invitations"] = counts["No response"]
    paper["invitations_pending"] = counts["Invitation pending"]
    paper["reviewer_status_counts"] = counts
    paper["invitation_counts"] = {"invited":len(panel), "accepted":counts["Submitted"]+paper["accepted_reviews_pending"], "declined":counts["Declined"], "pending":counts["Invitation pending"], "no_response":counts["No response"]}
    target = paper.get("target_review_count")
    if isinstance(target, (int, np.integer)):
        paper["coverage_gap"] = max(0, int(target)-counts["Submitted"]-paper["accepted_reviews_pending"])
    if internal:
        paper["reviewer_panel_as_of"] = panel
        all_received = _date(paper.get("all_reviews_received_date"))
        if pd.isna(all_received) or all_received > _date(snapshot):
            paper["all_reviews_received_date"] = "Not recorded"
            paper["days_since_all_reviews_received"] = None
    else:
        paper.pop("reviewer_panel_as_of", None)
        # Review reports, recommendations and other reviewers' identities are internal.
        results = paper.get("review_results", {})
        paper["review_results"] = {"completed_reviews": results.get("completed_reviews",counts["Submitted"])}
        if own:
            selected["status"] = own["status"]
            selected["invited_date"] = own.get("invited","Not recorded")
            selected["accepted_date"] = own.get("accepted","Not recorded")
            selected["submitted_date"] = own.get("submitted","Not recorded")
            selected["due_date"] = own.get("due","Not recorded")
            selected["days_overdue"] = own.get("days_overdue",0)
            selected["reminders_sent"] = own.get("reminders_sent","Not recorded")
            selected["last_reminder_date"] = own.get("last_reminder","Not recorded")
            selected["verified_assignment"] = own
        ctx["selected_reviewer"] = selected
    return ctx

def _who(r):
    name, rid = r["name"], r["reviewer_id"]
    return rid if name == rid else f"{name} ({rid})"

def local_context_paragraph(ctx):
    paper = ctx["paper"]
    role = ctx.get("recipient_role")
    task = ctx.get("task")
    tone = ctx.get("tone")
    if role == "Associate Editor":
        groups = {}
        for r in paper.get("reviewer_panel_as_of", []):
            status = r["status"]
            details = []
            if status == "Submitted" and r.get("submitted"):
                details.append("submitted "+r["submitted"])
            elif r.get("due"):
                details.append("due "+r["due"])
                if r.get("days_overdue"):
                    details.append(f'{r["days_overdue"]} days overdue')
            elif r.get("resolved"):
                details.append("closed "+r["resolved"])
            elif status == "Invitation pending":
                details.append("invited "+r["invited"])
            if r.get("last_reminder") and status == "Overdue":
                details.append("last reminder "+r["last_reminder"])
            entry = _who(r) + (" ("+"; ".join(details)+")" if details else "")
            groups.setdefault(status, []).append(entry)
        if not groups:
            return "No reviewer invitations have been recorded as of the selected date."
        lead = {"Collegial":"For context, here is where the individual assignments currently stand:",
                "Direct":"Current reviewer assignments:",
                "Firm":"For your follow-up, the outstanding and completed assignments are as follows:"}.get(tone,"Current reviewer assignments:")
        lines = [lead]
        for status in ["Overdue","Accepted - review pending","Accepted - deadline missing or invalid","Invitation pending","No response","Declined","Submitted"]:
            if status in groups:
                lines.append(f"- {status}: " + "; ".join(groups[status]) + ".")
        return "\n".join(lines)
    if role == "Reviewer":
        own = ctx.get("selected_reviewer", {}).get("verified_assignment", {})
        if task == "Overdue review reminder":
            parts=[]
            if own.get("accepted"):
                parts.append("You accepted the invitation on "+own["accepted"]+".")
            if own.get("last_reminder"):
                parts.append("Our last follow-up was on "+own["last_reminder"]+".")
            completed = paper.get("submitted_reviews",0)
            if completed:
                parts.append(f"{completed} other review report(s) have already been received; your assessment will help the editorial team complete its review.")
            return " ".join(parts)
        if task == "Progress check" and own.get("accepted"):
            return "Thank you for confirming your availability on "+own["accepted"]+". If anything has changed since then, a brief update would be helpful."
        if task == "Thank reviewer for submitted report" and own.get("submitted"):
            return "We recorded receipt of your report on "+own["submitted"]+"."
    return ""

def add_local_context(body, ctx):
    extra = local_context_paragraph(ctx)
    if not extra:
        return body
    # Insert before existing sign-off, retaining tone and editable original draft.
    parts = body.rsplit("\n\n", 1)
    if len(parts) == 2:
        return parts[0]+"\n\n"+extra+"\n\n"+parts[1]
    return body+"\n\n"+extra

def validate_draft_context(ctx):
    role = ctx.get("recipient_role")
    task = ctx.get("task")
    stage = str(ctx["paper"].get("stage","")).lower()
    review_closed = stage.startswith("resolved") or any(s in stage for s in ("waiting: ae recommendation","waiting: eic decision","waiting: decision letter"))
    if stage == "not yet submitted":
        return "This manuscript has not yet been submitted at the selected simulation date."
    if role == "Reviewer":
        status = ctx.get("selected_reviewer",{}).get("verified_assignment",{}).get("status")
        allowed = {"Overdue":{"Overdue review reminder","Progress check"},
                   "Accepted - review pending":{"Progress check"},
                   "Accepted - deadline missing or invalid":{"Progress check"},
                   "Invitation pending":{"Invitation follow-up"},
                   "Submitted":{"Thank reviewer for submitted report"},
                   "Declined":{"Acknowledge decline"},
                   "No response":{"Invitation follow-up"}}
        if task not in allowed.get(status,set()):
            return "This message purpose does not match the verified reviewer status. Choose a suitable purpose or contact the AE."
        if review_closed and task in {"Overdue review reminder","Invitation follow-up","Progress check"}:
            return "The review phase has closed. A reviewer reminder is no longer appropriate."
    if role == "Prospective reviewer" and (stage.startswith("resolved") or "decision letter" in stage):
        return "This paper is already resolved or awaiting its decision letter."
    if task == "AE recommendation reminder" and "waiting: ae recommendation" not in stage:
        return "The manuscript is not currently awaiting an AE recommendation."
    return None

def prepare_message_context(ctx):
    own = ctx.get("selected_reviewer", {}).get("verified_assignment", {})
    if own.get("status") == "No response" and ctx.get("task") == "Invitation follow-up":
        ctx["recipient_specific_instruction"] = "The invitation has already closed without a response. Acknowledge closure courteously; do not imply it is still active or ask the reviewer to complete a review."
    if own.get("status") == "Accepted - deadline missing or invalid":
        ctx["recipient_specific_instruction"] = "No valid deadline is recorded. Ask for an estimated completion date without claiming an agreed deadline."
    return ctx

def adjust_local_draft(subject, body, ctx):
    own = ctx.get("selected_reviewer", {}).get("verified_assignment", {})
    task = ctx.get("task")
    tone = ctx.get("tone")
    title = ctx["paper"]["paper_title"]
    pid = ctx["paper"]["paper_id"]
    recipient = ctx["recipient_name"]
    if task == "Invitation follow-up" and own.get("status") == "No response":
        subject = f"Review invitation update - manuscript {pid}"
        detail = f'We invited you on {own["invited"]} to review "{title}". The invitation closed without a response on {own["resolved"]}.'
        ask = {
            "Collegial": "We understand that schedules can be very demanding. Thank you for considering the invitation; we hope to work with you on another submission.",
            "Direct": "No further action is needed on this invitation. Thank you for considering the request.",
            "Firm": "We will proceed with other reviewer arrangements. No response is required for this closed invitation.",
        }.get(tone, "Thank you for considering our request.")
        body = f"Dear {recipient},\\n\\n{detail}\\n\\n{ask}\\n\\nBest regards,\\nEditorial Office"
    elif task == "Progress check" and own.get("status") == "Accepted - deadline missing or invalid":
        subject = f"Review timeline update - manuscript {pid}"
        ask = {"Collegial":"Could you kindly let us know when you might expect to submit your report? We appreciate your time and understand that other commitments can arise.",
               "Direct":"Please provide your estimated submission date so that we can update the editorial schedule.",
               "Firm":"Please confirm a realistic completion date or advise us promptly if your availability has changed."}.get(tone,"Please share your expected submission date.")
        body = f'Dear {recipient},\\n\\nThank you for agreeing to review "{title}" (manuscript {pid}). We do not currently have a valid review deadline recorded.\\n\\n{ask}\\n\\nBest regards,\\nEditorial Office'
    return subject, add_local_context(body, ctx)

def ensure_editor_details(body, ctx):
    """Guarantee that named outstanding reviewers appear in editor-facing AI drafts."""
    if ctx.get("recipient_role") != "Associate Editor":
        return body
    pending = [r for r in ctx["paper"].get("reviewer_panel_as_of", [])
               if r["status"] != "Submitted"]
    # Add the verified panel if the model summarized away any reviewer identity.
    if any(r["reviewer_id"].casefold() not in body.casefold()
           and (r["name"] == r["reviewer_id"] or r["name"].casefold() not in body.casefold())
           for r in pending):
        return add_local_context(body, ctx)
    return body

def save_draft_csv(path, row):
    """Preserve existing columns when the old Messages.csv has a different schema."""
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if path.exists() and path.stat().st_size:
        old = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        new = pd.concat([old, new], ignore_index=True, sort=False)
    tmp = path.with_suffix(path.suffix + ".tmp")
    new.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)
