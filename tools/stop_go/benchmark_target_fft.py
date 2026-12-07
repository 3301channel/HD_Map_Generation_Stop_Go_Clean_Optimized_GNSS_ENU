"""At most two saved station pairs; CPU-only exact FFT-candidate comparison."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np
from scipy import fft
import scipy

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from hdmap_common.pcd_io import read_pcd,xyz
from global_candidates import height_yaw_hypotheses


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoding(value):
    return json.dumps(value,sort_keys=True,allow_nan=False,
                      default=lambda a:a.tolist(),separators=(',',':'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pair-indices',type=int,nargs='+',default=[0,10])
    parser.add_argument('--maximum-points',type=int,default=20000)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if not 1<=len(args.pair_indices)<=2 or len(set(args.pair_indices))!=len(args.pair_indices):
        parser.error('select one or two distinct saved adjacent pairs')
    if not 30<=args.maximum_points<=30000 or not 1<=args.repeats<=3:
        parser.error('maximum points must be 30..30000 and repeats 1..3')
    if args.output.exists():parser.error('refuse to overwrite report')
    manifest=json.loads(args.manifest.read_text());stations=manifest['stations']
    bindings={str(args.manifest.resolve()):sha(args.manifest)}
    report=dict(scipy_version=scipy.__version__,gpu_executed=False,full_mapping_started=False,
        points_scope='Deterministic <=20k rows of saved imported station PCDs; no coarse voxelization/normals/FPFH/GICP. Both arms receive identical arrays.',
        timing_scope='Whole height_yaw_hypotheses, including local cache allocation; file reads, sampling and output encoding excluded.',
        threads=1,cases=[],input_sha256=bindings)
    with fft.set_workers(1):
        for index in args.pair_indices:
            if index<0 or index+1>=len(stations):parser.error('pair index outside manifest')
            clouds=[]
            for station in (stations[index+1],stations[index]):
                path=Path(station['cloud']);bindings[str(path)]=sha(path)
                if bindings[str(path)]!=station['cloud_sha256']:raise ValueError('saved station changed')
                _,raw=read_pcd(path,mmap=True);points=xyz(raw)
                points=points[np.isfinite(points).all(axis=1)]
                ids=np.linspace(0,len(points)-1,min(len(points),args.maximum_points),dtype=int)
                clouds.append(np.ascontiguousarray(points[ids],dtype=np.float64))
            row=dict(pair_index=index,points=[len(p) for p in clouds],runs=[])
            reference=None
            for repeat in range(args.repeats):
                for mode in ('reference','cached-target','reference'):
                    diag={}
                    started=time.perf_counter()
                    proposals=height_yaw_hypotheses(*clouds,fft_backend=mode,fft_diagnostics=diag)
                    elapsed=time.perf_counter()-started
                    exact=encoding(proposals)
                    if reference is None:reference=exact
                    row['runs'].append(dict(repeat=repeat,backend=mode,seconds=elapsed,
                        complete_candidates_exact=exact==reference,count=len(proposals),
                        candidates_sha256=hashlib.sha256(exact.encode()).hexdigest(),cache=diag))
            cpu=[r['seconds'] for r in row['runs'] if r['backend']=='reference']
            cached=[r['seconds'] for r in row['runs'] if r['backend']=='cached-target']
            row.update(exact=all(r['complete_candidates_exact'] for r in row['runs']),
                reference_median_seconds=statistics.median(cpu),cached_median_seconds=statistics.median(cached),
                speedup=statistics.median(cpu)/statistics.median(cached))
            report['cases'].append(row)
    if any(sha(path)!=digest for path,digest in bindings.items()):raise ValueError('frozen input changed')
    report['all_inputs_verified_after']=True
    report['passed']=all(c['exact'] for c in report['cases'])
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'passed':report['passed'],'cases':[
        {k:c[k] for k in ('pair_index','exact','reference_median_seconds','cached_median_seconds','speedup')}
        for c in report['cases']]}))
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
