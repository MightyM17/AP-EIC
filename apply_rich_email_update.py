"""Upgrade the existing paper-first email assistant without altering the app or data."""
import argparse
import datetime
from pathlib import Path
import shutil
import tokenize
import re

MARKER='# RICH_EMAIL_CONTEXT_V2'

def read(path):
    with tokenize.open(path) as f:
        return f.read()

def replace_once(s,old,new):
    if s.count(old)!=1:
        raise ValueError(f'Expected one existing integration line: {old!r}. Found {s.count(old)}. No files changed.')
    return s.replace(old,new,1)

def patch(s):
    if MARKER in s: return s
    if '# PAPER_WORKFLOW_UPDATE_V1' not in s:
        raise ValueError('Apply the previous paper_workflow_update first, or provide your current email assistant for a compatible update.')
    import_line='from journal_paper_workflow import enrich_context, adjust_local_draft, validate_draft_context, prepare_message_context, ensure_editor_details, save_draft_csv'
    s=replace_once(s,import_line,import_line+'\n'+MARKER+'\nfrom journal_paper_workflow import rich_local_draft, finalize_rich_draft')
    s=replace_once(s,'    draft_context = enrich_context(draft_context, paper_assignments, reviewers, asof)',
       '    draft_context = enrich_context(\n        draft_context, paper_assignments, reviewers, asof,\n        review_rows=review_rows, include_summary=include_summary,\n    )')
    s=replace_once(s,'            subject, body = _compose_local(task, tone, draft_context, optional_note)\n            subject, body = adjust_local_draft(subject, body, draft_context)',
       '            subject, body = rich_local_draft(draft_context)')
    s=replace_once(s,'            body = ensure_editor_details(body, draft_context)',
       '            subject, body, context_fallback = finalize_rich_draft(subject, body, draft_context)\n            if context_fallback:\n                generation_note = "Local contextual draft (AI omitted verified details)."')
    s=s.replace('150-260 words','150-300 words').replace('150–260 words','150-300 words')
    s=re.sub(r'max_output_tokens\s*=\s*1200\b','max_output_tokens=1800',s)
    return s

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',nargs='?',default='.')
    ap.add_argument('--check',action='store_true')
    args=ap.parse_args()
    root=Path(args.folder).expanduser().resolve()
    assistant=root/'paper_first_email_assistant.py'
    helper=root/'journal_paper_workflow.py'
    newhelper=Path(__file__).with_name('journal_paper_workflow_v2.py')
    oldhelper=read(helper)
    if 'def request_paper(' not in oldhelper or 'def enrich_context(' not in oldhelper:
        raise ValueError('Existing workflow helper is not recognized. No files changed.')
    # Preserve local navigation fixes and any other local helper functions by appending
    # only the new email-specific definitions, not replacing the existing helper.
    update=read(newhelper)
    suffix=update[update.index(MARKER):]
    if MARKER in oldhelper:
        helpertext=oldhelper
    else:
        helpertext=oldhelper.rstrip()+'\n\n'+suffix
    changes={assistant:patch(read(assistant)),helper:helpertext}
    for p,s in changes.items():compile(s,str(p),'exec')
    if args.check:
        print('Both files recognized; Python compilation successful. No files modified.')
        return
    backup=root/('backup_rich_email_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.mkdir()
    for p in changes:shutil.copy2(p,backup/p.name)
    try:
        for p,s in changes.items():
            tmp=p.with_suffix('.py.tmp');tmp.write_text(s,encoding='utf-8');tmp.replace(p)
    except Exception:
        for p in changes:shutil.copy2(backup/p.name,p)
        raise
    print('Email update applied. Backup:',backup)
    print('Journal data, chart navigation and all other app files unchanged.')

if __name__=='__main__':main()
