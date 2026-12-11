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
