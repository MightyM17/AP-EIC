"""Apply the AE-only email refinement on top of Rich Email Context V2."""
import argparse
from datetime import datetime
from pathlib import Path
import shutil
import tokenize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', nargs='?', default='.')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    path = Path(args.folder).expanduser().resolve() / 'journal_paper_workflow.py'
    with tokenize.open(path) as f:
        source = f.read()
    if '# RICH_EMAIL_CONTEXT_V2' not in source:
        raise SystemExit('Rich Email Context V2 not found. Install the previous rich_email_update first. No changes made.')
    if '# CONCISE_AE_EMAIL_V3' in source:
        print('AE refinement already installed. No changes made.')
        return
    addition = Path(__file__).with_name('ae_email_override.py').read_text(encoding='utf-8')
    updated = source.rstrip() + '\n\n' + addition
    compile(updated, str(path), 'exec')
    if args.check:
        print('Compatible; Python compilation successful. No files changed.')
        return
    backup = path.with_name('journal_paper_workflow.before_ae_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.py')
    shutil.copy2(path, backup)
    temp = path.with_suffix('.py.tmp')
    temp.write_text(updated, encoding='utf-8')
    temp.replace(path)
    print('AE-only update applied. Backup:', backup)
    print('All other files and email recipient types unchanged.')

if __name__ == '__main__':
    main()
