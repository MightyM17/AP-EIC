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

# RICH_EMAIL_CONTEXT_V2: email-only changes; navigation and persistence above unchanged.
from copy import deepcopy

_PENDING = {"Overdue", "Accepted - review pending", "Accepted - deadline missing or invalid"}
_TONES = ("Collegial", "Direct", "Firm")
_old_enrich_context = enrich_context
_old_validate_draft_context = validate_draft_context

def _known(v):
    s = _text(v)
    return s if s.lower() not in {"not recorded", "unknown", "not enough recorded history", "-", "\u2014"} else ""

def _clean_display(v):
    s = _known(v)
    for a,b in [("â€”","-"),("Â·"," | "),("â€œ",'"'),("â€\x9d",'"'),("â€™","'"),("\u2014","-"),("\u2013","-"),("\u201c",'"'),("\u201d",'"'),("\u2019","'")]:
        s=s.replace(a,b)
    return s

def _report_text(v):
    import ast
    s=_clean_display(v)
    if s.startswith("["):
        try:
            items=ast.literal_eval(s)
            if isinstance(items,list):return "; ".join(_clean_display(item) for item in items if _clean_display(item))
        except (ValueError,SyntaxError):pass
    return s

def _number(v):
    try:
        n=float(v)
        return int(n) if np.isfinite(n) and n>=0 and n.is_integer() else None
    except (ValueError, TypeError, OverflowError):
        return None

def _past_label(value, snap):
    dt=_date(value)
    return _date_label(dt) if pd.notna(dt) and dt<=snap else None

def enrich_context(ctx, paper_assignments, reviewers, snapshot, review_rows=None, include_summary=False):
    ctx=deepcopy(ctx)
    ctx=_old_enrich_context(ctx,paper_assignments,reviewers,snapshot)
    snap=_date(snapshot)
    p=ctx['paper']
    p['as_of_date']=_date_label(snap)
    for field in ('submission_date','date_assigned_to_AE','last_review_arrived','all_reviews_received_date'):
        p[field]=_past_label(p.get(field),snap)
    for field in ('days_since_submission','days_since_AE_assignment','days_since_last_review','days_since_all_reviews_received'):
        p[field]=_number(p.get(field))
    p['paper_title']=_clean_display(p.get('paper_title')) or 'the manuscript'
    ctx['recipient_name']=_clean_display(ctx.get('recipient_name')) or ctx.get('recipient_role','Colleague')
    panel=p.get('reviewer_panel_as_of',[])
    internal=ctx.get('recipient_role')=='Associate Editor'
    if internal:
        # Join only reviews with a verified submitted assignment. Never expose future reports.
        if isinstance(review_rows,pd.DataFrame) and 'ReviewerID' in review_rows:
            for r in panel:
                if r['status']!='Submitted': continue
                rows=review_rows[review_rows['ReviewerID'].astype(str)==r['reviewer_id']]
                if 'AssignmentID' in rows and r.get('assignment_id'):
                    rows=rows[rows['AssignmentID'].astype(str)==r['assignment_id']]
                if 'DateReviewSubmitted' in rows:
                    ds=pd.to_datetime(rows['DateReviewSubmitted'],errors='coerce',utc=True).dt.tz_convert(None)
                    rows=rows[ds.notna() & (ds<=snap)]
                if len(rows)!=1: continue
                row=rows.iloc[0]
                decision=_clean_display(row.get('Decision',row.get('Recommendation')))
                if decision:r['recommendation']=decision
                score=pd.to_numeric(row.get('Score'),errors='coerce')
                if pd.notna(score) and np.isfinite(score): r['score']=float(score)
                if include_summary:
                    for source,key in [('Summary','summary'),('Weaknesses','concerns'),('Conclusion','conclusion')]:
                        value=_report_text(row.get(source))
                        if value:r[key]=value[:400]
        if not include_summary:
            p.get('review_results',{}).pop('reviewer_concerns',None)
        p['reviewer_panel_as_of']=panel
    else:
        # Keep anonymous aggregates only; exclude reviewer history/identity beyond recipient.
        p.pop('reviewer_panel_as_of',None)
        selected=ctx.get('selected_reviewer',{})
        own=selected.get('verified_assignment',{})
        if own:
            selected['accepted_date']=own.get('accepted')
            selected['invited_date']=own.get('invited')
            selected['due_date']=own.get('due')
            selected['submitted_date']=own.get('submitted')
            selected['last_reminder_date']=own.get('last_reminder')
            selected['reminders_sent']=own.get('reminders_sent')
            selected['days_overdue']=own.get('days_overdue',0)
        # An extension flag with no dated evidence must not be claimed in a historical snapshot.
        selected.pop('extension_requested',None)
        if ctx.get('recipient_role')=='Prospective reviewer':
            ctx['selected_reviewer']={}
    return ctx

def _panel_lines(p):
    lines=[]
    order=['Overdue','Accepted - review pending','Accepted - deadline missing or invalid','Invitation pending','No response','Declined','Submitted']
    for status in order:
        for r in p.get('reviewer_panel_as_of',[]):
            if r['status']!=status:continue
            parts=[status.lower()]
            for k,label in [('invited','invited'),('accepted','accepted'),('due','due'),('submitted','submitted'),('resolved','invitation closed')]:
                if r.get(k):parts.append(f"{label} {r[k]}")
            if r.get('days_overdue'):parts.append(f"{r['days_overdue']} days overdue")
            if r.get('last_reminder'):parts.append(f"last reminder {r['last_reminder']}")
            if r.get('reminders_sent'):parts.append(f"{r['reminders_sent']} recorded reminder(s)")
            if r.get('recommendation'):parts.append('recommendation: '+r['recommendation'])
            if r.get('score') is not None:parts.append(f"score: {r['score']:g}")
            line=f"- {_who(r)}: "+'; '.join(parts)+'.'
            if r.get('concerns'):line+=' Recorded concerns: '+r['concerns']
            elif r.get('summary'):line+=' Review summary: '+r['summary']
            lines.append(line)
    return lines

def _named(p,statuses):
    return ', '.join(dict.fromkeys(_who(r) for r in p.get('reviewer_panel_as_of',[]) if r['status'] in statuses))

def _choose(tone, *options):
    return options[_TONES.index(tone) if tone in _TONES else 0]

def _paper_progress(p):
    facts=[]
    if p.get('submission_date'):
        facts.append('The manuscript was submitted on '+p['submission_date']+(f" ({p['days_since_submission']} days ago)" if p.get('days_since_submission') is not None else '')+'.')
    if _known(p.get('stage')):facts.append('Its current editorial stage is '+p['stage']+'.')
    n=int(p.get('submitted_reviews',0)); pending=int(p.get('accepted_reviews_pending',0)); target=_number(p.get('target_review_count'))
    facts.append(f"We have received {n} review report(s), with {pending} accepted assignment(s) still outstanding." if target is None else f"We have received {n} of the {target} targeted reviews; {pending} accepted assignment(s) remain outstanding.")
    return ' '.join(facts)

def _own_facts(ctx):
    r=ctx.get('selected_reviewer',{}).get('verified_assignment',{})
    status=r.get('status'); out=[]
    if r.get('invited'):out.append(f"The invitation was sent on {r['invited']}.")
    if r.get('accepted'):out.append(f"You accepted it on {r['accepted']}.")
    if r.get('due') and status in _PENDING:out.append(f"The recorded review deadline is {r['due']}.")
    if r.get('days_overdue'):out.append(f"The report is now {r['days_overdue']} days overdue.")
    if r.get('submitted'):out.append(f"We received your report on {r['submitted']}.")
    if r.get('resolved'):out.append(f"The invitation {'was declined' if status=='Declined' else 'closed without a response'} on {r['resolved']}.")
    if r.get('last_reminder') and status in _PENDING|{'Invitation pending'}:
        count=r.get("reminders_sent")
        out.append(f"Our most recent reminder was on {r['last_reminder']}." if not count else f"Our records show {count} previous reminder(s), most recently on {r['last_reminder']}.")
    return ' '.join(out)

def _history_line(ctx):
    h=ctx.get('selected_reviewer',{}).get('history')
    if isinstance(h,dict) and (h.get('completed_prior_reviews') or 0)>=2 and (h.get('on_time_rate_percent') or 0)>=80:
        return 'We have appreciated your reliable contributions to previous reviews.'
    return ''

def _specific_request(ctx):
    p=ctx['paper']; task=ctx['task']; tone=ctx['tone']; role=ctx.get('recipient_role')
    if role=='Associate Editor':
        overdue=_named(p,{'Overdue'}); pending=_named(p,{'Invitation pending'}); other=_named(p,_PENDING-{'Overdue'}); lost=_named(p,{'Declined','No response'})
        actions=[]
        if task in {'Reviewer recruitment update','Additional reviewer / disagreement','General AE status update'}:
            if overdue:actions.append('obtain a revised completion date from '+overdue+' and consider replacement if unavailable')
            if pending:actions.append('confirm availability with '+pending)
            if other:actions.append('monitor the remaining accepted assignments ('+other+') without treating them as overdue')
            if lost:actions.append('assess whether the closed invitations for '+lost+' need replacement')
        if task=='Reviewer recruitment update':actions.append('confirm whether additional invitations are needed to complete the reviewer panel')
        elif task=='Additional reviewer / disagreement':actions.append('assess whether additional expertise or independent adjudication is necessary, or whether the current evidence is sufficient')
        elif task=='AE recommendation reminder':actions.append('provide your independent recommendation or explain which specific issue still prevents it')
        else:actions.append('share your proposed next step and any support you need')
        action='; '.join(actions)
        return _choose(tone,'Could you please '+action+'? We appreciate the care required to manage this manuscript.','Please '+action+'.','Please prioritize the following: '+action+'. A concrete update will help prevent avoidable editorial delay.')
    if role=='Prospective reviewer':
        return _choose(tone,'Would you be willing to consider the assignment? We would welcome your independent perspective and understand if your current commitments prevent you from accepting.','Please confirm whether you can undertake the review and your likely availability. If unavailable, a decline is equally helpful.','Please confirm your availability or decline the invitation promptly so that we can plan the next editorial step.')
    if task=='Overdue review reminder':return _choose(tone,'Could you let us know when you expect to submit? If your availability has changed, we would be grateful for an update so we can accommodate it where possible.','Please submit your report or provide a realistic revised completion date. Let us know if you cannot complete the assignment.','Please confirm a firm expected submission date or let us know promptly if you cannot complete the review. If necessary, the editorial team may need to make alternative arrangements.')
    if task=='Invitation follow-up':
        if ctx.get('selected_reviewer',{}).get('status')=='No response':return _choose(tone,'We understand that other commitments can make it difficult to respond. Thank you for considering the invitation; we hope to work with you on a future manuscript.','The invitation is closed and no response is required. Thank you for considering our request.','We will proceed with alternative reviewer arrangements. No action is required on the closed invitation.')
        return _choose(tone,'Would you be able to help with this manuscript? We understand that schedules are busy; a brief reply either way would help us plan.','Please accept or decline the invitation so that we can confirm the reviewer panel.','Please confirm your availability promptly. If you are unable to take this on, a decline will allow us to approach another reviewer.')
    if task=='Progress check':
        missing=not ctx.get('selected_reviewer',{}).get('due_date')
        if missing:return _choose(tone,'Could you share an estimated completion date? We would be happy to coordinate a realistic timeline.','Please provide an estimated submission date; no valid deadline is recorded.','Please confirm a realistic completion date or notify us if your availability has changed.')
        return _choose(tone,'We hope the review is progressing well. Could you let us know if you anticipate needing any additional time?','Please confirm whether you expect to submit by the recorded deadline.','Please confirm your ability to meet the recorded deadline, or notify us promptly if your availability has changed.')
    if task=='Thank reviewer for submitted report':return _choose(tone,'Thank you for the time and thought you devoted to this manuscript. Your report will help the editorial team assess the submission. We greatly appreciate your contribution.','Thank you for completing the assignment. Your report is available for editorial assessment.','Receipt of your report is confirmed. Thank you for completing the assignment; no further action is requested unless clarification is needed.')
    return _choose(tone,'We appreciate your letting us know and completely understand that other commitments may take priority. We hope to work with you again.','Thank you for confirming that you are unavailable. We will proceed with reviewer recruitment as needed.','Your decline has been recorded. We will make alternative arrangements if required; no further response is needed.')

def rich_local_draft(ctx):
    """Generate complete, role-aware and tone-specific emails without an LLM."""
    p=ctx['paper']; task=ctx['task']; tone=ctx['tone']; role=ctx.get('recipient_role'); pid=p['paper_id']; title=p['paper_title']; recipient=ctx['recipient_name']
    subj={
        'Overdue review reminder':('Checking in on your review','Overdue review: response requested','Action requested: outstanding review'),
        'Invitation follow-up':('Following up on our review invitation','Review invitation status','Review invitation: status confirmation'),
        'Progress check':('A brief check-in on your review','Review progress update','Confirmation of review timeline'),
        'Thank reviewer for submitted report':('Thank you for your thoughtful review','Acknowledgement of review receipt','Review receipt confirmed'),
        'Acknowledge decline':('Thank you for considering our invitation','Acknowledgement of declined invitation','Review invitation closure'),
        'Reviewer recruitment update':('Checking in on reviewer recruitment','Reviewer recruitment update requested','Action requested: reviewer recruitment'),
        'Additional reviewer / disagreement':('Your advice on additional review coverage','Assessment of additional review needs','Action requested: review coverage assessment'),
        'AE recommendation reminder':('Checking in on your editorial recommendation','AE recommendation requested','Action requested: pending AE recommendation'),
        'General AE status update':('A brief manuscript progress update','Manuscript status update requested','Action requested: editorial status update'),
        'Replacement reviewer invitation':('An invitation to review for our journal','Independent review invitation','Availability requested for review'),
        'Adjudicating reviewer invitation':('An invitation for your independent perspective','Independent assessment invitation','Availability requested for independent assessment'),
    }[task]
    subject=f'{_choose(tone,*subj)} - Manuscript {pid}'
    reference=f'"{title}" (Manuscript {pid})'
    if role=='Associate Editor':
        intro=_choose(tone,f'I hope you are well. Thank you for your work in handling {reference}. I wanted to share the current editorial picture and discuss the next steps.',f'I am writing regarding {reference} to review the outstanding editorial actions.',f'I am writing to request your attention to the editorial progress of {reference}. We need to establish the next appropriate action.')
        details=_paper_progress(p)
        if p.get('date_assigned_to_AE'):details+=f" The assignment to you is recorded on {p['date_assigned_to_AE']}."
        lines=_panel_lines(p)
        if lines:details+='\n\n'+_choose(tone,'For context, here is the current reviewer-by-reviewer position:','Reviewer assignment details:','The following recorded assignments require your assessment:')+'\n'+'\n'.join(lines)
        else:details+=' No issued reviewer invitations are recorded at this snapshot.'
        if task in {'Additional reviewer / disagreement','AE recommendation reminder'}:
            results=p.get('review_results',{}); dist=results.get('recommendation_distribution',{}); sr=results.get('score_range')
            if dist:details+='\n\nRecorded recommendations: '+', '.join(f'{v} {k}' for k,v in dist.items())+'.'
            if sr is not None and pd.notna(sr):details+=f' The recorded score range is {float(sr):g} points.'
            if task=='AE recommendation reminder' and p.get('all_reviews_received_date'):details+=' The review package was recorded as complete on '+p['all_reviews_received_date']+'.'
            if task=='Additional reviewer / disagreement':details+=' Differences in scores or recommendations are signals for editorial assessment, not an automatic requirement for another reviewer.'
    elif role=='Prospective reviewer':
        intro=_choose(tone,f'I hope you are doing well. We would welcome your independent assessment of {reference}.',f'We would like to invite you to provide an independent review of {reference}.',f'The editorial office is seeking an independent assessment of {reference} and would like to confirm your availability.')
        candidate=ctx.get('candidate') or {}; persona=_clean_display(candidate.get('Persona') or candidate.get('ReviewerPersona'))
        details='We are looking for a fresh assessment of the manuscript on its own merits.'
        focus_map={
            'method':'the soundness of the methodology and whether the evidence supports the claims',
            'statistic':'the statistical analysis, uncertainty estimates and validity of the conclusions',
            'reproduc':'the experimental detail and reproducibility of the reported findings',
            'empirical':'the experimental design, baselines and robustness of the evaluation',
            'clarity':'the clarity of the argument and presentation of the contribution',
            'deployment':'the practical applicability of the method and the realism of the evaluation',
            'theory':'the theoretical assumptions and justification for the main claims',
            'novel':'the originality and significance of the contribution',
            'adversarial':'the assumptions, limitations and robustness of the proposed approach',
        }
        focus=next((v for k,v in focus_map.items() if k in persona.lower()),'')
        if focus:details+=' We would particularly welcome an assessment of '+focus+'.' 
        if task=='Adjudicating reviewer invitation':details+=' Please assess the strengths, limitations and support for the principal claims independently; the editorial team will consider your report alongside the existing evidence.'
        else:details+=' An additional assessment would help the editorial team assemble an adequate review record.'
        details+=' If you accept, the editorial office can coordinate the review materials and a suitable deadline with you.'
    else:
        own=ctx.get('selected_reviewer',{}).get('verified_assignment',{}); status=own.get('status')
        if task in {'Overdue review reminder','Progress check'}:intro=_choose(tone,f'I hope you are well. Thank you again for agreeing to review {reference}.',f'I am writing about your accepted review assignment for {reference}.',f'I am writing to confirm the status and completion timeline of your review of {reference}.')
        elif task=='Thank reviewer for submitted report':intro=_choose(tone,f'Thank you very much for your review of {reference}.',f'We are acknowledging receipt of your review of {reference}.',f'This message confirms receipt of your report for {reference}.')
        elif task=='Acknowledge decline':intro=f'Thank you for responding to our invitation to review {reference}.'
        else:intro=_choose(tone,f'I hope you are well. I wanted to follow up on our invitation to review {reference}.',f'I am writing regarding the review invitation for {reference}.',f'I am contacting you to confirm the invitation status for {reference}.')
        details=_own_facts(ctx)
        if task in {'Progress check','Overdue review reminder'}:
            completed=int(p.get('submitted_reviews',0)); outstanding=int(p.get('accepted_reviews_pending',0))
            if completed:details+=f' We have already received {completed} other report(s).'
            if outstanding==1:details+=' Your report is the only outstanding accepted assignment at present.'
            elif outstanding>1:details+=' Your report is among the outstanding assessments we are coordinating.'
            details+=' Your update will help us plan the editorial assessment and minimize unnecessary delay for the authors.'
            if tone=='Collegial' and _history_line(ctx):details+=' '+_history_line(ctx)
    ask=_specific_request(ctx)
    note=_clean_display(ctx.get('optional_note'))
    if note:ask+='\n\nAdditional editorial request: '+note
    close=_choose(tone,'With thanks and best wishes,','Best regards,','Regards,')
    return subject,'\n\n'.join(x for x in [f'Dear {recipient},',intro,details.strip(),ask,close+'\nEditorial Office'] if x)

def prepare_message_context(ctx):
    ctx['recipient_specific_instruction']=(
        'Use the verified assignment dates, individual recipient and concrete next steps. '
        'Write in several natural paragraphs, generally 150-300 words for complex cases; shorter is fine for acknowledgements. '
        'Collegial: appreciative and flexible. Direct: factual and concise. Firm: clear urgency only when justified. '
        'Never invent a deadline, promise, reminder, expertise match or delay.'
    )
    role=ctx.get('recipient_role')
    if role=='Associate Editor':ctx['recipient_specific_instruction']+=' Identify each relevant reviewer by ID/name, individual status, due/submission date, and overdue days where recorded. Distinguish accepted-but-not-due from overdue. Include review recommendations and substantive concerns only when supplied. Preserve AE judgment.'
    else:ctx['recipient_specific_instruction']+=' Never disclose other reviewer identities, recommendations, scores, confidential reports, or internal workload/persona labels. Use the recipient\'s own verified assignment or the independent-review purpose; aggregate progress only if appropriate.'
    own=ctx.get('selected_reviewer',{}).get('verified_assignment',{})
    if own.get('status')=='No response':ctx['recipient_specific_instruction']+=' The invitation is closed. Do not ask the reviewer to accept or submit a report.'
    if own.get('status')=='Accepted - deadline missing or invalid':ctx['recipient_specific_instruction']+=' There is no valid deadline; ask for an estimate, not compliance with a deadline.'
    ctx['suggested_next_action']=_specific_request(ctx)
    return ctx

def adjust_local_draft(subject, body, ctx):
    # Retain compatibility with the previous updater's existing call sites.
    return rich_local_draft(ctx)

def ensure_editor_details(body, ctx):
    """Fall back to a fully contextual draft if the AI omits critical verified facts."""
    role=ctx.get('recipient_role'); task=ctx['task']; folded=body.casefold()
    required=[]
    recipient=_known(ctx.get('recipient_name'))
    if recipient and recipient.casefold() not in folded:return rich_local_draft(ctx)[1]
    if role=='Associate Editor':
        for r in ctx['paper'].get('reviewer_panel_as_of',[]):
            if not any(s and s.casefold() in folded for s in (r['reviewer_id'],r['name'])):
                return rich_local_draft(ctx)[1]
            required.extend(r.get(k) for k in ('due','submitted','resolved','last_reminder') if r.get(k))
    elif role=='Reviewer':
        r=ctx.get('selected_reviewer',{}).get('verified_assignment',{})
        keys={'Overdue review reminder':('accepted','due','last_reminder'), 'Progress check':('accepted','due'), 'Invitation follow-up':('invited','resolved'), 'Thank reviewer for submitted report':('submitted',), 'Acknowledge decline':('resolved',)}.get(task,())
        required.extend(r[k] for k in keys if r.get(k))
    # Accept different formatting of the same date; use the local draft if absent.
    for d in required:
        dt=_date(d)
        if pd.isna(dt):continue
        formats=[d,dt.strftime('%Y-%m-%d'),dt.strftime('%B %d, %Y'),dt.strftime('%d %B %Y'),dt.strftime('%b %d, %Y')]
        variants=set(formats+[re.sub(r'\b0([1-9])\b',r'\1',v) for v in formats])
        if not any(v.casefold() in folded for v in variants):return rich_local_draft(ctx)[1]
    return body

def finalize_rich_draft(subject,body,ctx):
    checked=ensure_editor_details(body,ctx)
    if checked!=body:return rich_local_draft(ctx)+(True,)
    return subject,body,False

# CONCISE_AE_EMAIL_V3
# Only AE drafting is changed. All other roles delegate to V2 unchanged.
_ae_v2_prepare = prepare_message_context
_ae_v2_local = rich_local_draft
_ae_v2_ensure = ensure_editor_details
_ae_v2_finalize = finalize_rich_draft


def _ae_join(items):
    items = list(dict.fromkeys(items))
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _ae_relevant(p, task):
    rows = p.get('reviewer_panel_as_of', [])
    active = [r for r in rows if r.get('status') in _PENDING | {'Invitation pending'}]
    # Only mention closed invitations when recruitment/replacement is relevant.
    closed = [r for r in rows if r.get('status') in {'Declined', 'No response'}]
    target = _number(p.get('target_review_count'))
    gap = _number(p.get('coverage_gap'))
    if gap is None and target is not None:
        gap = max(0, target - int(p.get('submitted_reviews', 0)) - int(p.get('accepted_reviews_pending', 0)))
    if task in {'Reviewer recruitment update', 'Additional reviewer / disagreement', 'General AE status update'} and (gap is None or gap > 0):
        active += closed
    # Once review is closed, do not escalate stale outstanding assignments.
    stage = str(p.get('stage', '')).lower()
    if stage.startswith('resolved') or 'waiting: eic decision' in stage or 'waiting: decision letter' in stage:
        return []
    return active


def _ae_compact_paper(p, task):
    keys = ('paper_id', 'paper_title', 'stage', 'submitted_reviews', 'accepted_reviews_pending', 'target_review_count', 'all_reviews_received_date')
    out = {k: p[k] for k in keys if k in p}
    out['reviewer_panel_as_of'] = []
    for row in _ae_relevant(p, task):
        keys = ['reviewer_id', 'name', 'status']
        if row['status'] in _PENDING:
            keys += ['due', 'days_overdue']
        out['reviewer_panel_as_of'].append({k: row[k] for k in keys if k in row and row[k] is not None})
    results = p.get('review_results', {})
    # No numerical scores, score range, raw review paragraphs, timestamps dump or table data.
    if task in {'Additional reviewer / disagreement', 'AE recommendation reminder'}:
        decisions = [str(k) for k, v in results.get('recommendation_distribution', {}).items() if _known(k) and v]
        out['recommendation_labels'] = decisions
        sr = results.get('score_range')
        try:
            score_diff = float(sr) >= 2
        except (TypeError, ValueError):
            score_diff = False
        out['review_assessments_differ'] = len(decisions) > 1 or score_diff or bool(p.get('review_assessments_differ'))
        # Preserve an already compact context if called again.
        if not decisions and 'recommendation_labels' in p:
            out['recommendation_labels'] = p['recommendation_labels']
    # Keep explicit stage for validation; keep the review completion date only for the recommendation task.
    if task != 'AE recommendation reminder':
        out.pop('all_reviews_received_date', None)
    return out


def _ae_status_sentence(p):
    rows = p.get('reviewer_panel_as_of', [])
    parts = []
    overdue = [r for r in rows if r['status'] == 'Overdue']
    if overdue:
        labels = [_who(r) + (f" ({r['days_overdue']} days overdue)" if r.get('days_overdue') else '') for r in overdue]
        parts.append('We are still awaiting the overdue report' + ('s from ' if len(overdue) > 1 else ' from ') + _ae_join(labels) + '.')
    pending = [r for r in rows if r['status'] in _PENDING - {'Overdue'}]
    if pending:
        names = [_who(r) + (f" (due {r['due']})" if r.get('due') else '') for r in pending]
        parts.append(_ae_join(names) + (' have' if len(pending) > 1 else ' has') + ' accepted but not yet submitted.')
    invites = [_who(r) for r in rows if r['status'] == 'Invitation pending']
    if invites:
        parts.append('We are awaiting an invitation response from ' + _ae_join(invites) + '.')
    for status, phrase in [('Declined', ' declined the invitation'), ('No response', ' did not respond to the invitation')]:
        names = [_who(r) for r in rows if r['status'] == status]
        if names:
            parts.append(_ae_join(names) + phrase + '.')
    return ' '.join(parts)


def _ae_request(p, task, tone):
    overdue = any(r['status'] == 'Overdue' for r in p.get('reviewer_panel_as_of', []))
    stage = str(p.get('stage', '')).lower()
    if stage.startswith('resolved') or 'waiting: eic decision' in stage or 'waiting: decision letter' in stage:
        action = 'let us know if any editorial follow-up is still needed'
    elif task == 'Reviewer recruitment update':
        action = ('follow up on the overdue report and assess whether further invitations are needed' if overdue else 'confirm the next steps for reviewer recruitment and whether further invitations are needed')
    elif task == 'Additional reviewer / disagreement':
        action = 'assess whether another independent review would add meaningful evidence or whether the current reports are sufficient'
    elif task == 'AE recommendation reminder':
        action = ('confirm whether the outstanding assignments are still needed before providing your recommendation' if p.get('reviewer_panel_as_of') else 'provide your independent recommendation or let us know if any issue remains unresolved')
    elif overdue:
        action = 'follow up on the overdue review and let us know whether a replacement is necessary'
    else:
        action = 'share the next editorial step and let us know if you need any support'
    return _choose(tone, 'Could you please ' + action + '? Thank you for your help with this manuscript.', 'Please ' + action + '.', 'Please prioritize this manuscript and ' + action + '. A clear update would help avoid unnecessary delay.')


def rich_local_draft(ctx):
    if ctx.get('recipient_role') != 'Associate Editor':
        return _ae_v2_local(ctx)
    task, tone = ctx['task'], ctx['tone']
    p = _ae_compact_paper(ctx['paper'], task)
    title, pid = p['paper_title'], p['paper_id']
    reference = f'"{title}" (Manuscript {pid})'
    subjects = {
        'Reviewer recruitment update': ('Checking in on reviewer recruitment', 'Reviewer recruitment update', 'Action requested: reviewer recruitment'),
        'Additional reviewer / disagreement': ('Your advice on additional review', 'Additional review assessment', 'Action requested: review coverage'),
        'AE recommendation reminder': ('Checking in on your recommendation', 'AE recommendation requested', 'Action requested: pending recommendation'),
        'General AE status update': ('A brief manuscript update', 'Manuscript status update', 'Action requested: manuscript progress'),
    }
    subject = _choose(tone, *subjects.get(task, subjects['General AE status update'])) + f' - Manuscript {pid}'
    intro = _choose(tone, f'I hope you are well. Thank you for handling {reference}. I wanted to check in on its progress.', f'I am writing regarding the editorial progress of {reference}.', f'I would appreciate your attention to the next editorial step for {reference}.')
    n = int(p.get('submitted_reviews', 0))
    progress = f'We have received {n} review report' + ('' if n == 1 else 's') + ' so far.'
    stage = str(p.get('stage', '')).lower()
    if 'waiting: eic decision' in stage:
        progress += ' The manuscript is awaiting the EIC decision.'
    elif 'waiting: decision letter' in stage:
        progress += ' The decision letter is pending.'
    elif stage.startswith('resolved'):
        progress += ' The editorial workflow is complete.'
    if task == 'AE recommendation reminder':
        if p.get('all_reviews_received_date') and not p.get('accepted_reviews_pending'):
            progress += ' The review package was recorded as complete on ' + p['all_reviews_received_date'] + '.'
        progress += ' The manuscript is awaiting your recommendation.'
    statuses = _ae_status_sentence(p)
    if statuses:
        progress += ' ' + statuses
    if p.get('review_assessments_differ'):
        labels = p.get('recommendation_labels', [])
        progress += (' The recommendations differ (' + _ae_join(labels) + ').' if len(labels) > 1 else ' The assessments differ and may benefit from your editorial judgment.')
    ask = _ae_request(p, task, tone)
    note = _clean_display(ctx.get('optional_note'))
    if note:
        ask += '\n\n' + note
    close = _choose(tone, 'With thanks and best wishes,', 'Best regards,', 'Regards,')
    body = '\n\n'.join([f"Dear {ctx['recipient_name']},", intro, progress, ask, close + '\nEditorial Office'])
    return subject, body


def prepare_message_context(ctx):
    if ctx.get('recipient_role') != 'Associate Editor':
        return _ae_v2_prepare(ctx)
    ctx = deepcopy(ctx)
    ctx['paper'] = _ae_compact_paper(ctx['paper'], ctx['task'])
    ctx['recipient_specific_instruction'] = (
        'For this Associate Editor email, these instructions override generic length and detail requirements. '
        'Aim for 90-160 words; use short natural paragraphs rather than a table or full reviewer-by-reviewer log. '
        'Mention the manuscript, the specific reason for writing, and a concrete next action. '
        'Name each outstanding reviewer using the supplied name or ID; include overdue days or an upcoming due date only where useful. '
        'Mention declined or unanswered invitations only when relevant to recruitment. '
        'Do not list submitted reviewers, scores, score ranges, workload metrics, raw review summaries, table values, '
        'routine invitation/acceptance dates, or every field in the context. If assessments differ, briefly mention that fact, '
        'without numerical scores. Preserve the AE\'s independent judgment. Never invent facts. '
        'Collegial is appreciative, Direct is succinct, Firm is clear about the needed action without unnecessary pressure.'
    )
    ctx['suggested_next_action'] = _ae_request(ctx['paper'], ctx['task'], ctx['tone'])
    return ctx


def ensure_editor_details(body, ctx):
    if ctx.get('recipient_role') != 'Associate Editor':
        return _ae_v2_ensure(body, ctx)
    p = _ae_compact_paper(ctx['paper'], ctx['task'])
    folded = body.casefold()
    import re
    recipient = _known(ctx.get('recipient_name'))
    # Allow additional words for unusually large panels or a long title/note.
    local_body = rich_local_draft(ctx)[1]
    limit = max(180, len(local_body.split()) + 15)
    invalid = (recipient and recipient.casefold() not in folded) or len(body.split()) > limit
    invalid = invalid or bool(re.search(r'\b(?:score range|priority score|ml delay risk|active workload|reviewer persona|recommendation distribution|score\s*[:=]|\d+(?:\.\d+)?\s*/\s*10)\b', folded))
    invalid = invalid or bool(re.search(r'(?m)^\s*\|.*\|\s*$', body))
    for r in p.get('reviewer_panel_as_of', []):
        if r['status'] in _PENDING | {'Invitation pending'}:
            if not any(str(r.get(k, '')).casefold() in folded for k in ('reviewer_id', 'name') if r.get(k)):
                invalid = True
    return local_body if invalid else body


def finalize_rich_draft(subject, body, ctx):
    if ctx.get('recipient_role') != 'Associate Editor':
        return _ae_v2_finalize(subject, body, ctx)
    checked = ensure_editor_details(body, ctx)
    if checked != body:
        return rich_local_draft(ctx) + (True,)
    return subject, body, False
