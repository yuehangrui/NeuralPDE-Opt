"""Fixed HINTS validation traces and exploratory error-mode/cycle evidence."""
import time
import numpy as np
from scipy.sparse.linalg import spsolve
from .common import bind_case,csv_table,dump,manifest_file,read,require,save_figure,sha

SETTINGS=dict(period=10,eta=.9,omega=2/3,rtol=1e-8,atol=1e-12,maxiter=10000)
MODES=((1,1),(2,2),(16,16),(32,32))


def _norm(vector,matrix):
    vector=np.asarray(vector,dtype=np.float64)
    require(vector.ndim==1 and vector.size>0 and np.isfinite(vector).all(),'Invalid error vector')
    scale=float(np.max(np.abs(vector)))
    if scale==0:return 0.
    unit=vector/scale
    value=float(unit@(matrix@unit))
    require(np.isfinite(value) and value>0,'Invalid positive error norm')
    result=scale*np.sqrt(value)
    require(np.isfinite(result) and result>0,'Error norm is not representable')
    return float(result)


def mode_propagation(matrix,mass,phi,k,error,omega=2/3,period=10):
    """Compare the two matrix-product orders for this fixed linear corrector."""
    error=np.asarray(error,dtype=np.float64)
    diagonal=matrix.diagonal()
    require(error.ndim==1 and matrix.shape==(len(error),len(error)) and mass.shape==matrix.shape,
            'Mode/system dimensions differ')
    require(phi.ndim==2 and phi.shape[0]==len(error) and k.shape==(phi.shape[1],phi.shape[1]),
            'Reduced correction dimensions differ')
    require(np.isfinite(error).all() and np.isfinite(phi).all() and np.isfinite(k).all()
            and np.all(diagonal>0) and type(period) is int and period>=1,'Invalid propagation data')
    classical=lambda e:e-omega*(matrix@e)/diagonal
    neural=lambda e:e-phi@(k@(phi.T@(matrix@e)))
    def repetitions(value):
        for _ in range(period-1):value=classical(value)
        return value
    states=dict(jacobi_one=classical(error),neural_one=neural(error),
                neural_then_relax=repetitions(neural(error)),relax_then_neural=neural(repetitions(error)))
    denominator_l2=_norm(error,mass)
    denominator_energy=_norm(error,matrix)
    require(min(denominator_l2,denominator_energy)>0,'Zero error probe')
    ratios={name:dict(l2_ratio=_norm(value,mass)/denominator_l2,
                      energy_ratio=_norm(value,matrix)/denominator_energy) for name,value in states.items()}
    return states,ratios


def run(rt,output,indices=(0,5,10,15)):
    import matplotlib.pyplot as plt
    data=rt.data['cf']
    require(len(indices)==4 and len(set(indices))==4 and all(type(i) is int and 0<=i<len(data['y']) for i in indices),
            'Declare four distinct validation PDE indices')
    models={}
    basis_path=manifest_file(rt,'results/ch03/varmion_v1','basis.npz')
    manifest_file(rt,'results/ch03/varmion_v1','normalization.json')
    for row in rt.rows:
        if row['family']!='hints':continue
        bind_case(rt,row,need_predictions=False)
        model,basis=rt.predictors.build(row,'cpu')
        models[row['seed']]=(model,{key:value.detach().cpu().clone() for key,value in model.state_dict().items()})
    require(set(models)=={0,1,2},'Incomplete HINTS seed inventory')
    system=rt.P1System(64,.01)
    interior=system.interior
    mass=system.mass[interior][:,interior].tocsr()
    phi=np.asarray(basis[interior],dtype=np.float64)
    records=[]
    history_rows=[]
    modal=[]
    solutions={}
    figure,axes=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
    modes=[('jacobi',None)]+[(mode,seed) for mode in ['fixed','safeguarded'] for seed in [0,1,2]]
    for panel,index in enumerate(indices):
        start=time.perf_counter()
        full,bfull=system.assemble(data['c'][index],data['f'][index])
        matrix=full[interior][:,interior].tocsr()
        rhs=bfull[interior]
        assembly_seconds=time.perf_counter()-start
        exact=spsolve(matrix,rhs)
        conditioned={}
        conditioning={}
        for seed,(model,_) in models.items():
            start=time.perf_counter()
            with rt.torch.no_grad():
                k=model.matrix(rt.torch.as_tensor(data['c'][index:index+1],dtype=rt.torch.float32))[0].double().cpu().numpy()
            require(k.shape==(phi.shape[1],phi.shape[1]) and np.isfinite(k).all(),'Invalid conditional inverse')
            conditioned[seed]=k
            conditioning[seed]=time.perf_counter()-start
        for mode,seed in modes:
            corrector=None if seed is None else lambda residual,seed=seed:phi@(conditioned[seed]@(phi.T@residual))
            start=time.perf_counter()
            value,info=rt.hybrid.solve(matrix,rhs,corrector,mode=mode,trace=True,**SETTINGS)
            traced_solve_seconds=time.perf_counter()-start
            actual=rt.hybrid.weighted_residual_norm(rhs-matrix@value,matrix.diagonal())
            require(abs(actual-info['final_residual'])<=1e-12*max(info['rhs_norm'],1.),'Trace final residual differs')
            require(len(info['residual_history'])==info['iterations']+1,'Trace does not match iteration count')
            if info['converged']:
                require(_norm(value-exact,mass)/_norm(exact,mass)<1e-6,'Converged flag differs from direct solve')
            if mode=='safeguarded':
                require(info['max_accepted_neural_ratio']<=SETTINGS['eta']+1e-12,'Safeguard ratio violated')
            require(info['max_classical_observed_ratio']<=info['classical_contraction_bound']+1e-5,
                    'Classical contraction certificate violated')
            key=f'val_{index:03d}__{mode}__s{seed}'
            record=dict(key=key,index=index,sample_id=str(data['sample_id'][index]),mode=mode,seed=seed,
                relative_discrete_l2=_norm(value-exact,mass)/_norm(exact,mass),
                assembly_seconds=assembly_seconds,conditioning_seconds=0. if seed is None else conditioning[seed],
                traced_solve_seconds=traced_solve_seconds,**info)
            records.append(record)
            solutions[key]=value
            for step,residual in enumerate(info['residual_history']):
                history_rows.append(dict(key=key,step=step,residual=residual,relative_residual=residual/info['rhs_norm']))
            curve=np.array(info['residual_history'])/info['rhs_norm']
            style='-' if mode!='fixed' else '--'
            label='Jacobi' if seed is None else f'{mode}, seed {seed}'
            color='black' if seed is None else f'C{seed}'
            axes.flat[panel].semilogy(np.arange(len(curve)),np.maximum(curve,1e-17),style,color=color,label=label,lw=1.2)
        axis=axes.flat[panel]
        axis.axhline(SETTINGS['rtol']+SETTINGS['atol']/records[-1]['rhs_norm'],color='.6',ls=':',lw=1)
        axis.set(title=f"Validation PDE {index}",xlabel='Accepted iteration updates',ylabel='Relative weighted residual')
        axis.grid(True,alpha=.2)
        for kx,ky in MODES:
            points=system.mesh.nodes[interior]
            error=np.sin(kx*np.pi*points[:,0])*np.sin(ky*np.pi*points[:,1])
            error/=_norm(error,mass)
            for seed,k in conditioned.items():
                _,ratios=mode_propagation(matrix,mass,phi,k,error,period=SETTINGS['period'])
                for action,ratio in ratios.items():
                    modal.append(dict(index=index,sample_id=str(data['sample_id'][index]),seed=seed,
                        mode_x=kx,mode_y=ky,action=action,**ratio))
        print('HINTS_TRACE_PDE',index,'solves',len(records),flush=True)
    axes.flat[0].legend(fontsize=7,ncol=2)
    figure.suptitle('Fixed retained HINTS: validation traces (zeros displayed at 1e-17)')
    save_figure(figure,output,'hints_validation_traces')
    figure,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    actions=['jacobi_one','neural_one','neural_then_relax','relax_then_neural']
    for axis,metric in zip(axes,['l2_ratio','energy_ratio']):
        for action in actions:
            values=[np.mean([r[metric] for r in modal if (r['mode_x'],r['mode_y'])==mode and r['action']==action]) for mode in MODES]
            axis.semilogy(range(len(MODES)),np.maximum(values,1e-17),'o-',label=action)
        axis.set_xticks(range(len(MODES)),[f'({i},{j})' for i,j in MODES])
        axis.set(xlabel='Prescribed sine error mode',ylabel=metric,title='Mean over 4 validation coefficients x 3 seeds')
        axis.grid(True,alpha=.2)
    axes[0].legend(fontsize=7)
    save_figure(figure,output,'hints_modal_cycle_diagnostics')
    for model,state in models.values():
        require(all(rt.torch.equal(value.detach().cpu(),state[key]) for key,value in model.state_dict().items()),
                'A retained model/buffer changed during inference')
    scalar=[{k:v for k,v in r.items() if k not in ['residual_history','neural_events']} for r in records]
    csv_table(output/'hints_solves.csv',scalar)
    csv_table(output/'hints_residual_history.csv',history_rows)
    csv_table(output/'hints_modal_ratios.csv',modal)
    np.savez_compressed(output/'hints_solutions.npz',**solutions)
    summary=dict(solves=len(records),validation_pdes=4,indices=list(indices),settings=SETTINGS,
        converged=sum(r['converged'] for r in records),all_safeguarded_converged=all(r['converged'] for r in records if r['mode']=='safeguarded'),
        records=records,modal_records=modal,
        interpretation='Modal/cycle probes are fixed-model diagnostics, not tuning or a universal spectral guarantee. Traced solve timings include trace overhead and are not speed benchmarks.',
        classical_problem='Public nodal-P1 coefficient/source system; distinct from analytic-field reference quadrature used for FNO accuracy/cost.',
        state_and_checkpoint_unchanged=True)
    require(len(records)==28,'Unexpected HINTS trace scope')
    dump(output/'HINTS_TRACES.json',summary)
    return {k:v for k,v in summary.items() if k not in ['records','modal_records']}
