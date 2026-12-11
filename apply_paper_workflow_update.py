'''Update the three existing Python files; keep data and unrelated code intact.'''
import ast
import argparse
import datetime
from pathlib import Path
import re
import shutil
import tokenize

MARKER = "# PAPER_WORKFLOW_UPDATE_V1"

def read(path):
    with tokenize.open(path) as f:
        return f.read()

def replace_once(s, old, new, desc):
    if s.count(old) != 1:
        raise ValueError(f"Expected exactly one {desc}, found {s.count(old)}.")
    return s.replace(old, new, 1)

def bounds(s, node):
    lines = s.splitlines(keepends=True)
    return sum(map(len, lines[:node.lineno-1])), sum(map(len, lines[:node.end_lineno]))

def replace_node(s, node, new):
    a,b=bounds(s,node)
    return s[:a]+new+s[b:]

def tab(s, name):
    nodes=[n for n in ast.parse(s).body if isinstance(n,ast.If)
           and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name)
           and n.test.left.id=="selected_tab" and len(n.test.comparators)==1
           and isinstance(n.test.comparators[0],ast.Constant) and n.test.comparators[0].value==name]
    if len(nodes)!=1:
        raise ValueError(f"Cannot identify unique {name} block")
    return nodes[0]

def patch_main(s):
    if MARKER in s:
        return s
    tree=ast.parse(s)
    nav=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="nav_options" for t in n.targets))
    a,b=bounds(s,nav)
    options=ast.literal_eval(nav.value)
    options=[x for x in options if x!="Communications"]
    new="nav_options = "+repr(options)+"\n"
    s=s[:a]+new+MARKER+"\nfrom journal_paper_workflow import apply_pending_navigation, apply_pending_paper\napply_pending_navigation(st)\n"+s[b:]
    p=tab(s,"Paper POV")
    a,b=bounds(s,p)
    block=s[a:b]
    match=re.search(r'(?m)^[ \t]+selected_label\s*=\s*st\.selectbox\(',block)
    if not match:
        raise ValueError("Paper selector not recognized")
    pos=match.start()
    block=block[:pos]+"    apply_pending_paper(st, paper_options)\n"+block[pos:]
    c=tab(s,"Communications")
    ca,cb=bounds(s,c)
    comm=s[ca:cb]
    if "render_paper_first_email_assistant(" not in comm:
        raise ValueError("Unexpected Communications implementation")
    comm_body="".join(comm.splitlines(keepends=True)[1:])
    comm_body=replace_once(comm_body,"papers=paper_state,","papers=paper_state[paper_state['PaperID'].astype(str).str.replace(r'\\.0$', '', regex=True) == str(pid)],","communications papers argument")
    block=block.rstrip()+"\n\n    st.divider()\n    st.subheader('Paper communications')\n"+comm_body+"\n"
    s=replace_node(s,c,"")
    p=tab(s,"Paper POV")
    s=replace_node(s,p,block)
    return s

def patch_scatter(s):
    if MARKER in s:
        return s
    node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=="render_review_turnaround_scatter")
    a,b=bounds(s,node)
    return s[:a]+SCATTER+"\n"+s[b:]

def patch_email(s):
    if MARKER in s:
        return s
    tree=ast.parse(s)
    future=[n for n in tree.body if isinstance(n,ast.ImportFrom) and n.module=="__future__"]
    if future:
        _, pos=bounds(s,future[-1])
    elif isinstance(tree.body[0],ast.Expr) and isinstance(tree.body[0].value,ast.Constant) and isinstance(tree.body[0].value.value,str):
        _,pos=bounds(s,tree.body[0])
    else:
        pos=0
    s=s[:pos]+"\n"+MARKER+"\nfrom journal_paper_workflow import enrich_context, adjust_local_draft, validate_draft_context, prepare_message_context, ensure_editor_details, save_draft_csv\n"+s[pos:]
    old='    selected_label = st.selectbox("Select active manuscript", paper_options, key="paper_first_active_manuscript")'
    s=replace_once(s,old,'    if len(paper_options) == 1:\n        selected_label = paper_options[0]\n    else:\n    '+old,"paper-first selector")
    s=s.replace('st.header("Communications")','st.markdown("#### Editorial email assistant")')
    s=s.replace('candidate_name = candidate["name"]','candidate_name = _clean(candidate.get("Name") or candidate.get("name") or candidate.get("ReviewerID") or ctx.get("recipient_name"), "Prospective reviewer")')
    needle='    draft_context["recipient_role"] = recipient_role'
    s=replace_once(s,needle,needle+'''
    if selected_record is not None:
        draft_context["selected_reviewer"]["assignment_id"] = selected_record["AssignmentID"]
    draft_context = enrich_context(draft_context, paper_assignments, reviewers, asof)
    draft_context = prepare_message_context(draft_context)
    validation_error = validate_draft_context(draft_context)
    if validation_error:
        st.warning(validation_error)
        return''',"draft context recipient assignment")
    needle='            subject, body = _compose_local(task, tone, draft_context, optional_note)'
    s=replace_once(s,needle,needle+'\n            subject, body = adjust_local_draft(subject, body, draft_context)',"local draft call")
    s=re.sub(r'100\s*[^\d\n]{1,4}180 words','150-260 words',s)
    s=re.sub(r'max_output_tokens\s*=\s*750\b','max_output_tokens=1200',s)
    needle='"Adapt structure and vocabulary substantially to the selected tone.",'
    s=replace_once(s,needle,needle+'''
                "For Associate Editor recipients, identify each relevant reviewer by recorded name or ID, with their status, due/submission dates and overdue days. Do not replace known identities with only counts.",
                "For reviewer recipients, personalize using their own assignment, deadline, verified reminders and available history. Keep all other reviewer identities and report contents confidential.",
                "Use paragraph breaks; a short reviewer-status list is welcome in editor-facing emails. Be specific rather than generic; length may be 150-260 words or longer when needed.",
                "Never report future events as completed, or invent any missing deadline.",\n                "Follow recipient_specific_instruction when provided; it overrides generic task wording.",''',"AI prompt instructions")
    s=s.replace('tone, str(asof.date()), optional_note, str(include_summary),','tone, str(asof.date()), optional_note, str(include_summary),\n        str(selected_record.get("AssignmentID", "") if selected_record else ""),\n        str(candidate.get("ReviewerID", "") if candidate else ""),')
    # Preserve exact existing draft editing/save UI; ensure named details if AI omits them.
    old = '            subject, body = result["subject"], result["body"]'
    s=replace_once(s,old,old+'\n            body = ensure_editor_details(body, draft_context)',"AI draft result")
    old='        pd.DataFrame([row]).to_csv(out_path, mode="a", header=not out_path.exists(), index=False, encoding="utf-8-sig")'
    if old in s:
        s=replace_once(s,old,'        save_draft_csv(out_path, row)',"draft CSV saving")
    # Repair previously corrupted literals consistently in this module.
    s=s.replace('Accepted  ” not due','Accepted - not due').replace('Accepted  ” due date missing','Accepted - due date missing')
    s=s.replace(' Â· ', ' | ').replace('  ” ', ' - ')
    s=s.replace(' œ{title} ', "'{title}'")
    return s

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",nargs="?",default=".")
    parser.add_argument("--check",action="store_true",help="Validate patches without writing")
    args=parser.parse_args()
    root=Path(args.folder).expanduser().resolve()
    files={"unified_journal_app_latest.py":patch_main,"journal_scatter_time3x.py":patch_scatter,"paper_first_email_assistant.py":patch_email}
    helper=Path(__file__).with_name("journal_paper_workflow.py")
    changes={}
    for name, transform in files.items():
        path=root/name
        original=read(path)
        updated=transform(original)
        compile(updated,str(path),"exec")
        changes[path]=updated
    helper_text=read(helper)
    compile(helper_text,"journal_paper_workflow.py","exec")
    if args.check:
        print("All three patches recognized and compile successfully. No files written.")
        return
    backup=root/("backup_paper_workflow_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    backup.mkdir()
    for path in changes:
        shutil.copy2(path,backup/path.name)
    helper_dest=root/helper.name
    if helper_dest.exists():
        shutil.copy2(helper_dest,backup/helper.name)
    try:
        for path,updated in {**changes,helper_dest:helper_text}.items():
            temp=path.with_suffix(".py.tmp")
            temp.write_text(updated,encoding="utf-8")
            temp.replace(path)
    except Exception:
        for path in changes:
            shutil.copy2(backup/path.name,path)
        if (backup/helper.name).exists():
            shutil.copy2(backup/helper.name,helper_dest)
        elif helper_dest.exists():
            helper_dest.unlink()
        raise
    print("Updated all three files. Backups:",backup)
    print("No datasets were modified. Run: streamlit run unified_journal_app_latest.py")

SCATTER = '# PAPER_WORKFLOW_UPDATE_V1\ndef render_review_turnaround_scatter(papers, assignments, reviews, snapshot, recommendations=None):\n    import streamlit as st\n    import plotly.graph_objects as go\n    from journal_paper_workflow import selected_paper_id, request_paper\n    points = prepare_review_turnaround_points(papers, assignments, reviews, snapshot, recommendations)\n    st.subheader("Manuscript turnaround vs. submitted reviews")\n    st.caption("Each dot is a manuscript. Time increases left to right; reviews increase bottom to top. Few reviews and long processing times appear at the bottom-right. Click a dot to open the manuscript in Paper POV. Small vertical offsets separate overlapping dots; hover shows exact values.")\n    if points.empty:\n        st.info("No manuscripts were submitted by this simulation date.")\n        return\n    scope = st.radio("Manuscripts to show", ["All", "Active only", "Resolved only"], horizontal=True, key="review_turnaround_scope")\n    if scope != "All":\n        points = points[points["ResolutionState"] == scope.split()[0]].copy()\n    if points.empty:\n        st.info("No manuscripts match the selected filter.")\n        return\n    points = _spread_scatter_points(points)\n    colors = {0:"#EF4444",1:"#F59E0B",2:"#EAB308",3:"#22C55E",4:"#3B82F6"}\n    fig = go.Figure()\n    max_reviews = max(4,int(points["ReviewCountAsOf"].max()))\n    for count in range(max_reviews+1):\n        sub = points[points["ReviewCountAsOf"] == count]\n        fig.add_trace(go.Scatter(\n            x=sub["_yplot"] if not sub.empty else [None],\n            y=sub["_xplot"] if not sub.empty else [None],\n            mode="markers", name=f"{count} reviews",\n            customdata=sub[["PaperID","PaperTitle","ResolutionState","TimeType","ReviewCountAsOf","ElapsedDays","StageAsOf"]].to_numpy(dtype=object) if not sub.empty else None,\n            marker=dict(color=colors.get(count,"#8B5CF6"),size=11,opacity=.86,line=dict(width=.7,color="rgba(255,255,255,.5)")),\n            hovertemplate="<b>%{customdata[1]}</b><br>Paper: %{customdata[0]}<br>Submitted reviews: %{customdata[4]}<br>Time: %{customdata[5]:.1f} days<br>Stage: %{customdata[6]}<br>%{customdata[3]}<extra></extra>",\n        ))\n    max_days = max(1.,float(points["ElapsedDays"].max()))\n    candidates=[0,15,30,45,60,90,120,180,240,360,480,600,720,900,1200,1500,1800,2400]\n    ticks=[]\n    for day in candidates:\n        if day <= max_days*1.06 and (not ticks or np.sqrt(day)-np.sqrt(ticks[-1])>=1.35):\n            ticks.append(day)\n    if len(ticks)<2:\n        ticks=sorted(set([0,round(max_days,1)]))\n    fig.update_xaxes(title="Time elapsed / turnaround (days; square-root spacing)",tickmode="array",tickvals=[np.sqrt(v) for v in ticks],ticktext=[str(v) for v in ticks],autorange=False,range=[-.4,np.sqrt(max_days*1.12)+.2],showgrid=True,zeroline=False)\n    fig.update_yaxes(title="Number of reviews submitted",tickmode="array",tickvals=list(range(max_reviews+1)),autorange=False,range=[-.52,max_reviews+.52],showgrid=True,zeroline=False)\n    fig.update_layout(height=620,hovermode="closest",clickmode="event+select",dragmode="select",margin=dict(l=70,r=30,t=70,b=65),legend=dict(orientation="h",y=1.04,title_text="Submitted reviews"))\n    epoch = st.session_state.get("_journal_scatter_epoch",0)\n    try:\n        state = st.plotly_chart(fig,use_container_width=True,key=f"review_turnaround_clickable_scatter_{epoch}",on_select="rerun",selection_mode="points")\n    except TypeError:\n        st.plotly_chart(fig,use_container_width=True,key=f"review_turnaround_legacy_{epoch}")\n        st.caption("Update Streamlit to enable click navigation: pip install -U streamlit")\n        options={f"{r.PaperID} - {r.PaperTitle}":str(r.PaperID) for r in points.itertuples()}\n        choice=st.selectbox("Choose manuscript",[None]+list(options),format_func=lambda v:v or "Select a manuscript",key=f"review_turnaround_fallback_{epoch}")\n        if choice:\n            request_paper(st,options[choice])\n        return\n    chosen = selected_paper_id(state,fig)\n    if chosen is not None and chosen in set(points["PaperID"].astype(str)):\n        request_paper(st,chosen)\n'

if __name__=="__main__":
    main()
