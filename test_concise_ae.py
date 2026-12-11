"""Regression tests. Run with V2 helper installed as journal_paper_workflow.py."""
import importlib.util
from pathlib import Path
from copy import deepcopy
import sys
import pandas as pd

folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path('.')
base = (folder / 'journal_paper_workflow.py').read_text(encoding='utf-8')
base = base.split('# CONCISE_AE_EMAIL_V3')[0]
addition = Path(__file__).with_name('ae_email_override.py').read_text(encoding='utf-8')
old, new = {}, {}
exec(compile(base, 'baseline', 'exec'), old)
exec(compile(base+'\n'+addition, 'updated', 'exec'), new)
rows = [
    {'reviewer_id':'R001','name':'R001','status':'Overdue','due':'01 Oct 2026','days_overdue':14,'score':2,'concerns':'Raw report text'},
    {'reviewer_id':'R002','name':'R002','status':'Accepted - review pending','due':'28 Oct 2026'},
    {'reviewer_id':'R003','name':'R003','status':'Submitted','submitted':'20 Sep 2026','score':5,'concerns':'Raw report text'},
    {'reviewer_id':'R004','name':'R004','status':'Declined','resolved':'12 Sep 2026'},
]
paper = {'paper_id':'1','paper_title':'Sample manuscript','stage':'In review: partial reviews received','target_review_count':4,'submitted_reviews':1,'accepted_reviews_pending':2,'coverage_gap':1,'reviewer_panel_as_of':rows,'review_results':{'completed_reviews':1,'recommendation_distribution':{'Major Revision':1,'Reject':1},'score_range':3,'reviewer_concerns':['Raw report text']}}
for task in ['Reviewer recruitment update','Additional reviewer / disagreement','AE recommendation reminder','General AE status update']:
    drafts=[]
    for tone in ['Collegial','Direct','Firm']:
        ctx={'paper':deepcopy(paper),'task':task,'tone':tone,'recipient_role':'Associate Editor','recipient_name':'AE001','optional_note':''}
        if task=='AE recommendation reminder':ctx['paper']['stage']='Waiting: AE recommendation'
        prior=old['rich_local_draft'](old['prepare_message_context'](deepcopy(ctx)))[1]
        compact=new['prepare_message_context'](ctx)
        subject,body=new['rich_local_draft'](compact)
        drafts.append(body)
        assert 'R001' in body and 'R002' in body and 'R003' not in body
        assert 'Raw report text' not in str(compact) and 'score_range' not in str(compact)
        assert 'score range' not in body.lower() and len(body.split()) < len(prior.split())
        assert new['finalize_rich_draft'](subject,body,compact)==(subject,body,False)
        assert new['finalize_rich_draft']('generic','Dear AE001, please follow up.',compact)[2]
        assert new['finalize_rich_draft'](subject,body+'\nScore range: 3',compact)[2]
    assert len(set(drafts))==3
for task in ['Overdue review reminder','Invitation follow-up','Progress check','Thank reviewer for submitted report','Acknowledge decline','Replacement reviewer invitation','Adjudicating reviewer invitation']:
    for tone in ['Collegial','Direct','Firm']:
        role='Prospective reviewer' if 'invitation' in task and task!='Invitation follow-up' else 'Reviewer'
        ctx={'paper':deepcopy(paper),'task':task,'tone':tone,'recipient_role':role,'recipient_name':'R001','selected_reviewer':{'verified_assignment':rows[0]},'candidate':{'Persona':'Methodology reviewer'},'optional_note':''}
        a=old['prepare_message_context'](deepcopy(ctx));b=new['prepare_message_context'](deepcopy(ctx))
        assert a==b
        assert old['rich_local_draft'](a)==new['rich_local_draft'](b)
        s,t=old['rich_local_draft'](a)
        assert old['finalize_rich_draft'](s,t,a)==new['finalize_rich_draft'](s,t,b)
print('PASS: 12 concise AE variants; 21 other variants unchanged; AI fallback checks.')
