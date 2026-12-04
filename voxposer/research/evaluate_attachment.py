"""Fixed pilot-calibrated detector; evaluator labels never enter predictions."""
import json
from pathlib import Path

import click
import numpy as np


def detect(rows, channel):
    values = np.asarray([row[channel] for row in rows], dtype=float).reshape(len(rows), -1)
    magnitude = np.linalg.norm(values, axis=1)
    reference = float(np.median(magnitude[:20]))
    if reference < 1e-6:
        return dict(status='abstain_no_reference_signal', alarm_step=None)
    count = 0
    alarm = None
    for step in range(20, len(rows)):
        count = count+1 if magnitude[step] < 0.3*reference else 0
        if count == 3:
            alarm = step
            break
    return dict(status='evaluated', reference_magnitude=reference, alarm_step=alarm)


@click.command()
@click.argument('root', type=click.Path(exists=True, path_type=Path))
def main(root):
    records = []
    for path in sorted(root.rglob('result.json')):
        result = json.loads(path.read_text())
        if result.get('status') != 'measured':
            records.append(dict(path=str(path), status='measurement_failed', result=result))
            continue
        rows = json.loads((path.parent/'observations.json').read_text())
        # Only this section reads evaluator truth, after sensor-only inference.
        predictions = {name: detect(rows, name) for name in ['gripper_touch_forces', 'joint_forces']}
        gripper_alarm = next((i for i, row in enumerate(rows[20:], 20) if row['gripper_open'] != 0), None)
        oracle = json.loads((path.parent/'evaluator_only.json').read_text())
        loss_step = next((i for i, row in enumerate(oracle) if not row['attached']), None)
        # Existing held-out data contains a stationary-hold experiment. World
        # motion is only diagnostic here; moving-arm trials require relative pose.
        drop_evidence = None
        if result['case'] in ['maintained', 'forced_release']:
            origin = np.asarray(oracle[19]['lid_world'])
            displacement = [float(np.linalg.norm(np.asarray(row['lid_world'])-origin)) for row in oracle[20:]]
            drop_evidence = dict(scope='stationary-hold world displacement diagnostic',
                                 max_displacement_m=max(displacement),
                                 exceeds_2cm=bool(max(displacement) > 0.02))
        records.append(dict(path=str(path), seed=result['seed'], case=result['case'],
                            predictions=predictions, gripper_open_alarm=gripper_alarm,
                            evaluator_detachment_step=loss_step,
                            evaluator_drop_evidence=drop_evidence,
                            evidence='simulated attachment loss, not frictional slip'))
    report = dict(protocol='20-sample calibration; magnitude below30% reference for3samples',
                  threshold_source='Chosen after seed7 pilot, freeze before heldout11/23/31',
                  notes='Detachment is not necessarily a drop: physical finger contact can retain an unparented object. No general slip-detection claim.', records=records)
    (root/'detection_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
