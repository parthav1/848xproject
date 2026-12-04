"""Collect actual trial outputs; missing trials are never counted as failures."""
import html
import json
from pathlib import Path

import click


@click.command()
@click.option('--root', type=click.Path(path_type=Path), default=Path(__file__).resolve().parent)
def main(root):
    rows = []
    paths = sorted((root / 'qwen_results').glob('*/*/result.json'))
    paths += sorted((root / 'qwen_reruns').glob('*/*/result.json'))
    for path in paths:
        result = json.loads(path.read_text())
        result['record_kind'] = 'numerical_rerun' if 'qwen_reruns' in path.parts else 'initial_trial'
        result['result_file'] = str(path.relative_to(root))
        rows.append(result)
    failures_without_result = []
    exits = sorted((root / 'qwen_results').glob('*/*/exit_code.txt'))
    exits += sorted((root / 'qwen_reruns').glob('*/*/exit_code.txt'))
    for path in exits:
        if not (path.parent / 'result.json').exists():
            failures_without_result.append(dict(trial=str(path.parent.relative_to(root)), exit_code=int(path.read_text())))
    report = dict(completed_trial_records=rows, process_exits_without_result=failures_without_result,
                  note='Functional smoke trials only; not a benchmark success-rate estimate.')
    (root / 'experiment_status.json').write_text(json.dumps(report, indent=2))
    cards = []
    table_rows = []
    for row in rows:
        directory = str(Path(row['result_file']).parent)
        run = root/Path(directory).parent
        audit_path = run/'closedloop_audit.json'
        audit_rows = json.loads(audit_path.read_text())['trials'] if audit_path.exists() else []
        measured = next((item for item in audit_rows if item['trial']==Path(directory).name), {})
        method = 'original demo' if 'map_refresh_waypoints' not in row else ('periodic' if row['map_refresh_waypoints'] else 'single-plan demo')
        if row.get('stale_target_map'): method = 'frozen target map'
        if row.get('event_target_map'): method = 'event target map'
        if row.get('view_pilot'): method = 'view: '+row['view_pilot']
        success = 'unknown' if row['final_success'] is None else ('success' if row['final_success'] else 'not successful')
        if not row.get('reached_language_program', 'instruction' in row):
            success = 'setup error before language program; policy not evaluated'
        if row.get('view_case_valid') is False:
            success = 'invalid occlusion setup; policy not evaluated'
        cost = measured.get('measured_map_call_wall_s')
        values = [Path(directory).parent.name, row['task'], row['seed'], method, success,
                  measured.get('actual_interventions', row.get('completed_interventions', '—')),
                  measured.get('actual_planning_calls', '—'),
                  measured.get('observed_event_rebuilds', '—') if row.get('event_target_map') else '—',
                  f'{cost:.3f}' if cost is not None else '—',
                  ('yes' if measured['occluder_contact_records'] else 'no') if measured.get('occluder_contact_records') is not None else '—', row['record_kind']]
        table_rows.append('<tr>'+''.join('<td>'+html.escape(str(value))+'</td>' for value in values)+'</tr>')
        video = '<img loading="lazy" src="'+html.escape(directory)+'/execution.gif">' if (root/directory/'execution.gif').exists() else '<p>No saved video yet.</p>'
        cards.append('<article><h2>'+html.escape(row['task'])+' / seed '+str(row['seed'])+' / '+html.escape(method)+'</h2><p>'+
                     html.escape(row.get('instruction') or '(no instruction: setup error before language program)')+' · '+success+' · '+html.escape(directory)+'</p>'+video+
                     '<p><a href="'+html.escape(row['result_file'])+'">Raw result</a></p></article>')
    table = '<table><thead><tr>'+''.join('<th>'+name+'</th>' for name in ['Run','Task','Seed','Method','Outcome','Events','Plans','Event rebuilds','Map-call seconds','Occluder contact','Record kind'])+'</tr></thead><tbody>'+''.join(table_rows)+'</tbody></table>'
    (root / 'model_results.html').write_text('<!doctype html><meta charset="utf-8"><title>Qwen actual results</title>'
        '<style>body{font:16px system-ui;max-width:1300px;margin:40px auto;padding:0 18px}article{border-top:1px solid #ddd;padding:20px}p{overflow-wrap:anywhere}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}table{font-size:13px}img{max-width:600px;width:100%}.scroll{overflow:auto}</style>'
        '<h1>Qwen2.5-Coder-14B-Instruct BF16: actual trial records</h1><p>Missing outputs are pending or infrastructure failures; they are not silently counted as task failures. Smoke trials do not estimate benchmark success rates.</p>'+
        '<p>Map-call seconds include event observer overhead when measured. Camera acquisitions are not inferred from rebuild counts. Numerical reruns remain separate records; do not pool them as independent trials. A dash is missing evidence, not zero.</p><div class="scroll">'+table+'</div>'+''.join(cards)+'<pre>'+html.escape(json.dumps(failures_without_result,indent=2))+'</pre>')
    print(json.dumps(dict(trial_records=len(rows), exits_without_results=len(failures_without_result))))


if __name__ == '__main__':
    main()
