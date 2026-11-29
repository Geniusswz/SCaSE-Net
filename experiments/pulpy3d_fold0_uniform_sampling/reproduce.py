"""Recalculate the public Pulpy3D fold-0 supplement from paired voxel counts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ('pvcnn', 'scase')
COUNT_KEYS = ('reference_pulp', 'reference_thin', 'reference_pulp_in_roi', 'reference_thin_in_roi',
              'sampled_pulp', 'sampled_thin', 'tp', 'thin_tp', 'fp')
SEEDS = (42, 43, 44, 45, 46)


def load_paired(path=HERE/'paired_counts.csv'):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda r: (int(r['group']), int(r['tooth']), int(r['seed'])))
    groups = np.array([int(r['group']) for r in rows])
    teeth = np.array([int(r['tooth']) for r in rows])
    seeds = np.array([int(r['seed']) for r in rows])
    if (len(rows) != 347*len(SEEDS) or len(set(groups)) != 30 or len(set(teeth)) != 347):
        raise ValueError('Unexpected numbers of test teeth, groups, or draws')
    if not np.all(teeth.reshape(-1,len(SEEDS)) == teeth[::len(SEEDS),None]):
        raise ValueError('Each tooth must retain all paired draws')
    if not np.all(seeds.reshape(-1,len(SEEDS)) == SEEDS):
        raise ValueError('Unexpected test-draw identifiers')
    common = [[int(r[k]) for k in COUNT_KEYS[:6]] for r in rows]
    models = [np.array([base+[int(r[f'{name}_{k}']) for k in COUNT_KEYS[6:]]
                       for base,r in zip(common,rows)],dtype=np.int64) for name in NAMES]
    return groups, seeds, models


def observations(t):
    ref, thin, roi, thin_roi, sampled, sampled_thin, tp, tp_thin, fp = t.T
    assert np.all((0 <= tp) & (tp <= sampled) & (sampled <= roi) & (roi <= ref) & (roi > 0))
    assert np.all((0 <= tp_thin) & (tp_thin <= sampled_thin) & (sampled_thin <= thin_roi) & (thin_roi <= thin))
    assert np.all((tp_thin <= tp) & (sampled_thin <= sampled)) and np.all(fp >= 0)

    def obs(num, denom):
        return np.divide(num, denom, out=np.full(len(num), np.nan), where=denom>0)

    return {
        'coverage': obs(sampled, ref),
        'roi_coverage': obs(sampled, roi),
        'conditional_recall': obs(tp, sampled),
        'roi_recall': obs(tp, roi),
        'roi_dice': obs(2*tp, roi+tp+fp),
        'whole_reference_recall': obs(tp, ref),
        'sampled_dice': obs(2*tp, sampled+tp+fp),
        'sampled_precision': obs(tp, tp+fp),
        'false_positives_per_tooth': fp,
        'thin_coverage': obs(sampled_thin, thin),
        'thin_roi_coverage': obs(sampled_thin, thin_roi),
        'thin_conditional_recall': obs(tp_thin, sampled_thin),
        'thin_roi_recall': obs(tp_thin, thin_roi),
    }


def aggregate(m):
    ref, thin, roi, thin_roi, sampled, sampled_thin, tp, thin_tp, fp = m.T
    return {
        'coverage': sampled/ref,
        'roi_coverage': sampled/roi,
        'conditional_recall': tp/sampled,
        'roi_recall': tp/roi,
        'roi_dice': 2*tp/(roi+tp+fp),
        'whole_reference_recall': tp/ref,
        'sampled_dice': 2*tp/(sampled+tp+fp),
        'sampled_precision': tp/(tp+fp),
        'thin_coverage': sampled_thin/thin,
        'thin_roi_coverage': sampled_thin/thin_roi,
        'thin_conditional_recall': thin_tp/sampled_thin,
        'thin_roi_recall': thin_tp/thin_roi,
    }


def per_tooth_observations(counts, draws_per_tooth):
    result = {}
    for key, col in observations(counts).items():
        per_seed = col.reshape(-1, draws_per_tooth)
        valid = np.isfinite(per_seed).sum(1)
        result[key] = np.divide(np.nansum(per_seed, 1), valid, out=np.full(len(valid), np.nan), where=valid>0)
    return result


def model_results(counts, draws_per_tooth):
    micro = aggregate(counts.sum(0))
    np.testing.assert_allclose(micro['roi_recall'], micro['roi_coverage']*micro['conditional_recall'], rtol=1e-12)
    np.testing.assert_allclose(micro['whole_reference_recall'], micro['coverage']*micro['conditional_recall'], rtol=1e-12)
    np.testing.assert_allclose(micro['thin_roi_recall'], micro['thin_roi_coverage']*micro['thin_conditional_recall'], rtol=1e-12)
    means = {key:float(np.nanmean(v)) for key,v in per_tooth_observations(counts, draws_per_tooth).items()}
    return dict(micro_voxels=micro, macro_teeth=means,
                counts=dict(zip(COUNT_KEYS, counts.sum(0).tolist())))


def paired_bootstrap(groups, values):
    source_ids, inverse = np.unique(groups, return_inverse=True)
    n = len(source_ids)
    rng = np.random.default_rng(42)
    draws = rng.multinomial(n, np.full(n, 1/n), size=10000)
    macro, micro = [], []
    for m in values:
        grouped = np.zeros((n, len(COUNT_KEYS)), dtype=np.int64)
        np.add.at(grouped, inverse, m)
        micro.append(aggregate(draws@grouped))
        d = {}
        tooth_group = inverse[::len(SEEDS)]
        for key,col in per_tooth_observations(m, len(SEEDS)).items():
            total = np.bincount(tooth_group, weights=np.nan_to_num(col, nan=0), minlength=n)
            valid = np.bincount(tooth_group, weights=np.isfinite(col), minlength=n)
            d[key] = (draws@total)/(draws@valid)
        macro.append(d)
    return {level:{key:np.percentile(b[key]-a[key], [2.5,97.5]).tolist() for key in a}
            for level,(a,b) in (('macro_teeth',macro),('micro_voxels',micro))}


def calculate(path=HERE/'paired_counts.csv'):
    groups,seeds,models = load_paired(path)
    pooled = {n:model_results(m,len(SEEDS)) for n,m in zip(NAMES,models)}
    intervals = paired_bootstrap(groups,models)
    paired = {level:{k:dict(delta=pooled['scase'][level][k]-pooled['pvcnn'][level][k],
                            ci95_source_bootstrap=ci) for k,ci in metrics.items()}
              for level,metrics in intervals.items()}
    per_seed = {n:{str(s):model_results(m[seeds==s],1) for s in SEEDS} for n,m in zip(NAMES,models)}
    deltas = {s:{level:{k:per_seed['scase'][s][level][k]-v for k,v in per_seed['pvcnn'][s][level].items()}
                 for level in paired} for s in map(str,SEEDS)}
    return dict(pooled=pooled,paired_scase_minus_pvcnn=paired,per_seed=per_seed,paired_deltas_per_seed=deltas)


def verify(expected, measured):
    if isinstance(measured,dict):
        if expected.keys()!=measured.keys():
            raise ValueError('Metrics differ from the published archive')
        for key,value in measured.items():
            verify(expected[key],value)
    else:
        np.testing.assert_allclose(measured,expected,rtol=1e-10,atol=1e-12)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true',help='Compare recomputed values against the archived results')
    parser.add_argument('--output',type=Path,help='Save the recalculated results as JSON')
    args=parser.parse_args()
    result=calculate()
    if args.verify:
        archive=json.loads((HERE/'aggregate_results.json').read_text(encoding='utf-8'))
        for key, section in result.items():
            verify(archive[key],section)
        print('Verified all pooled results, paired intervals, and all five draws.')
    metrics=result['paired_scase_minus_pvcnn']['macro_teeth']
    print('| Metric | PVCNN | SCaSE-Net | Difference [95% CI] |')
    print('| --- | ---: | ---: | ---: |')
    for k in ('coverage','thin_coverage','conditional_recall','thin_conditional_recall',
              'sampled_dice','roi_recall','roi_dice','false_positives_per_tooth'):
        scale=1 if k=='false_positives_per_tooth' else 100
        unit='' if scale==1 else '%'
        a,b=[result['pooled'][n]['macro_teeth'][k]*scale for n in NAMES]
        row=metrics[k]
        lo,hi=np.asarray(row['ci95_source_bootstrap'])*scale
        print(f"| {k} | {a:.2f}{unit} | {b:.2f}{unit} | {row['delta']*scale:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    if args.output:
        args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
