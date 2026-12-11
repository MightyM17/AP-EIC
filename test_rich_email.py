"""Synthetic unit tests; no API calls or Streamlit installation required."""
from copy import deepcopy
import pandas as pd
from journal_paper_workflow_v2 import enrich_context,prepare_message_context,rich_local_draft,finalize_rich_draft
snap=pd.Timestamp('2026-10-15')
a=pd.DataFrame([
 {'PaperID':1,'ReviewerID':'R001','AssignmentID':'A1','DateReviewerInvited':'2026-08-01','DateInvitationAccepted':'2026-08-03','DateReviewDue':'2026-09-30','DateLastReminderSent':'2026-10-05','NumRemindersSent':2,'InviteOutcome':'accept'},
 {'PaperID':1,'ReviewerID':'R002','AssignmentID':'A2','DateReviewerInvited':'2026-08-02','DateInvitationAccepted':'2026-08-05','DateReviewDue':'2026-10-30','InviteOutcome':'accept'},
 {'PaperID':1,'ReviewerID':'R003','AssignmentID':'A3','DateReviewerInvited':'2026-08-03','DateInvitationAccepted':'2026-08-04','DateReviewDue':'2026-09-25','DateReviewSubmitted':'2026-09-20','InviteOutcome':'accept'},
 {'PaperID':1,'ReviewerID':'R004','AssignmentID':'A4','DateReviewerInvited':'2026-08-04','DateInvitationResolved':'2026-08-07','InviteOutcome':'decline'},
 {'PaperID':1,'ReviewerID':'R005','AssignmentID':'A5','DateReviewerInvited':'2026-10-12','DateInvitationAccepted':'2026-11-01','InviteOutcome':'accept'},
 {'PaperID':1,'ReviewerID':'R006','AssignmentID':'A6','DateReviewerInvited':'2026-09-01','DateNoResponseTerminal':'2026-09-10','InviteOutcome':'no_response'},
 {'PaperID':1,'ReviewerID':'R007','AssignmentID':'A7','DateReviewerInvited':'2026-09-01','DateInvitationAccepted':'2026-09-02','InviteOutcome':'accept'},
 {'PaperID':1,'ReviewerID':'R999','AssignmentID':'A9','DateReviewerInvited':'2026-11-01','InviteOutcome':'accept'}])
r=pd.DataFrame([{'ReviewerID':f'R{i:03d}','Name':f'Reviewer {i}'} for i in range(1,8)])
reports=pd.DataFrame([{'ReviewerID':'R003','AssignmentID':'A3','DateReviewSubmitted':'2026-09-20','Decision':'Major Revision','Score':5,'Weaknesses':'Missing baseline experiment'},{'ReviewerID':'R001','AssignmentID':'A1','DateReviewSubmitted':'2026-11-20','Decision':'Reject','Score':2,'Weaknesses':'FUTURE SECRET'}])
base={'paper_id':'1','paper_title':'Sample manuscript','stage':'In review: partial reviews received','submission_date':'01 Aug 2026','days_since_submission':75,'date_assigned_to_AE':'02 Aug 2026','all_reviews_received_date':'01 Nov 2026','days_since_all_reviews_received':-17,'target_review_count':3,'review_results':{'completed_reviews':1,'recommendation_distribution':{'Major Revision':1},'score_range':None,'reviewer_concerns':['Missing baseline experiment']}}
tasks={'Overdue review reminder':'R001','Invitation follow-up':'R005','Progress check':'R002','Thank reviewer for submitted report':'R003','Acknowledge decline':'R004','Reviewer recruitment update':None,'Additional reviewer / disagreement':None,'AE recommendation reminder':None,'General AE status update':None,'Replacement reviewer invitation':'candidate','Adjudicating reviewer invitation':'candidate'}

def context(task,tone,rid):
    role='Associate Editor' if rid is None else 'Prospective reviewer' if rid=='candidate' else 'Reviewer'
    ctx={'paper':deepcopy(base),'task':task,'tone':tone,'recipient_role':role,'recipient_name':rid or 'AE001','selected_reviewer':{'reviewer_id':rid,'assignment_id':f'A{int(rid[1:])}' if rid and rid.startswith('R') else '', 'history':{'completed_prior_reviews':3,'on_time_rate_percent':100}},'candidate':{'Name':'New reviewer','Persona':'Methodology skeptic'} if rid=='candidate' else {},'optional_note':''}
    if task=='AE recommendation reminder':ctx['paper']['stage']='Waiting: AE recommendation'
    return prepare_message_context(enrich_context(ctx,a,r,snap,reports,True))

for task,rid in tasks.items():
    outputs=[]
    for tone in ['Collegial','Direct','Firm']:
        ctx=context(task,tone,rid);subject,body=rich_local_draft(ctx);outputs.append(body)
        assert subject and body and 'R999' not in body and 'FUTURE SECRET' not in body
        assert 'Not recorded' not in body and '01 Nov 2026' not in body
        if rid is None:
            assert all(f'R{i:03d}' in body for i in range(1,8))
            assert 'Missing baseline experiment' in body
            assert finalize_rich_draft('Generic','Generic body',ctx)[2]
        else:
            assert all(f'R{i:03d}' not in body for i in range(1,8) if f'R{i:03d}'!=rid)
            assert 'Missing baseline experiment' not in body
    assert len(set(outputs))==3,task
for rid in ['R006','R007']:
    task='Invitation follow-up' if rid=='R006' else 'Progress check'
    ctx=context(task,'Firm',rid); _,body=rich_local_draft(ctx)
    assert 'overdue' not in body.lower()
    if rid=='R006':assert 'closed without a response' in body and 'No action is required' in body
    else:assert 'realistic completion date' in body and 'recorded review deadline' not in body
print('PASS: 33 task/tone combinations, 2 special cases, verified dates, recipient privacy, AI context fallback.')
