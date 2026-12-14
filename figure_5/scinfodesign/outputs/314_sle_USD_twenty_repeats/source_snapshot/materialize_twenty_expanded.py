def materialize():
    protocol=run.checked_protocol(OUT)
    assert not (OUT/'MATERIALIZATION_STATUS.json').exists()
    target=pd.read_csv(OUT/'TARGET_DONORS.csv',dtype={'donor_id':str}).sort_values('donor_id').reset_index(drop=True)
    designs=pd.read_csv(OUT/'THRESHOLD_DESIGNS.csv')
    datasets=designs.dataset_id.tolist()+[FULL];di={d:i for i,d in enumerate(datasets)}
    old_genes=np.load(OLD/'GENE_CHECKPOINT.npz',allow_pickle=False)
    old_names=old_genes['datasets'].astype(str).tolist();old_indices=[old_names.index(d) for d in datasets]
    previous=old_genes['values']
    genes=np.full((20,len(datasets),len(target),len(CELL_TYPES_S3),len(old_genes['genes'])),np.nan,np.float32)
    genes[:10]=previous[:,old_indices];genes[:,di[FULL]]=previous[0,old_names.index(FULL)]
    mapped=old_genes['mapped'].copy();gene_names=old_genes['genes'].astype(str).copy()
    np.testing.assert_array_equal(old_genes['donor_ids'].astype(str),target.donor_id)
    means={};cells={};abundance={}
    with np.load(OLD/'FACTOR_CHECKPOINT.npz',allow_pickle=False) as f:
        for m in run.MODES:
            z=f[m+'__mean'];means[m]=np.full((20,len(datasets),len(target),z.shape[-1]),np.nan)
            cells[m]=np.zeros((20,len(datasets),len(target)),int);abundance[m]=np.zeros_like(cells[m],float)
            for part,obj in [('mean',means[m]),('cells',cells[m]),('abundance',abundance[m])]:
                old=f[m+'__'+part];obj[:10]=old[:,old_indices];obj[:,di[FULL]]=old[0,old_names.index(FULL)]
    old_bio=pd.read_csv(OLD/'DONOR_BIOLOGY_SUMMARIES.csv',dtype={'donor_id':str})
    bio=old_bio[old_bio.dataset_id.isin(datasets)].to_dict('records')
    full=old_bio[old_bio.dataset_id.eq(FULL)&old_bio['repeat'].eq(0)].to_dict('records')
    bio.extend(dict(row,repeat=r) for r in NEWREPS for row in full)
    realization=pd.read_csv(OLD/'DATASET_REALIZATION_BY_DONOR.csv',dtype={'donor_id':str})
    realizations=realization[realization.dataset_id.isin(designs.dataset_id)].to_dict('records')
    mapping=pd.read_csv(protocol['source_paths']['old_mapping'])
    table=pd.read_csv(protocol['source_paths']['table_s3']);np.testing.assert_array_equal(table.gene,gene_names)
    gene_raw=mapping.loc[mapped,'raw_index'].to_numpy(int)
    union_index=np.load(protocol['source_paths']['old_union']);union_lookup={v:j for j,v in enumerate(union_index)}
    gene_pos=np.array([union_lookup[v] for v in gene_raw])
    raw,obs,raw_ids=run.load_raw_and_obs(protocol,OUT);raw_lookup={g:j for j,g in enumerate(raw_ids)}
    outside=np.setdiff1d(np.arange(raw.shape[1]),union_index)
    with np.load(OUT/'qc/PRE_FILTER_CELL_METRICS.npz',allow_pickle=False) as z:
        qc_total=np.zeros(raw.shape[0],np.int64);qc_total[z['raw_row']]=z['total_counts'].astype(np.int64)
        qc_rows=np.sort(z['raw_row'])
    q=pd.read_csv(protocol['source_paths']['q_parameters']);q=q[q.downstream_eligible]
    bases={}
    for m in run.MODES:
        with np.load(protocol['source_paths']['basis_'+m],allow_pickle=True) as z:
            ids=q.loc[q['mode'].eq(m),'factor_id'].astype(str).to_numpy()
            pos=[list(z['factor_ids'].astype(str)).index(i) for i in ids]
            bases[m]=dict(mean=z['mean'].astype(float),sd=z['sd'].astype(float),loadings=z['loadings'][:,pos].astype(float),
                pos=np.array([union_lookup[raw_lookup[g]] for g in z['features'].astype(str)]))
    std=pd.read_csv(protocol['source_paths']['module_reference']);np.testing.assert_array_equal(std.gene,table.gene)
    up_pan=table.Module.eq('Up-Pan').to_numpy();up_mono=table.Module.eq('Up-Monocyte').to_numpy()
    new_runs=pd.read_csv(EXT/'RUN_MANIFEST.csv');ri={(r.dataset_id,r.repeat):i for i,r in enumerate(new_runs.itertuples())}
    work=WORK/'new_pseudobulk_workspace.int32'
    if work.exists():raise FileExistsError(work)
    counts=np.memmap(work,dtype=np.int32,mode='w+',shape=(len(new_runs),256,len(CELL_TYPES_S3),raw.shape[1]))
    metadata=[];hist={};seen_rows=[];replays=[]
    for i,meta in target.iterrows():
        donor=str(meta.donor_id)
        rows=np.flatnonzero((obs['donor_id']==donor)&(obs['disease_state']==str(meta.primary_state)))
        assert len(rows)==int(meta.n_primary_cells);seen_rows.append(rows)
        for rep in NEWREPS:
            seed=protocol['cell_order_seeds'][rep]
            order=np.array(sorted(rows,key=lambda j:(stable_hash(f"{seed}|{donor}|{obs['cell_id'][j]}"),str(obs['cell_id'][j]))))
            order=order[:min(int(designs.S_cells_per_donor.max()),len(order))]
            block=raw[order].tocsr();lib=np.asarray(block.sum(axis=1)).ravel().astype(np.int64)
            np.testing.assert_array_equal(lib,qc_total[order])
            union=block[:,union_index].tocsr();other=block[:,outside].tocsr()
            author=obs['author_cell_type'][order];cov=obs['ct_cov'][order]
            codes=np.array([CELL_TYPES_S3.index(x) for x in author])
            for d in designs.itertuples():
                take=min(int(d.S_cells_per_donor),len(rows));ds=d.dataset_id;a=di[ds]
                available=float(lib[:take].mean());p=min(1.,float(d.U_UMI_per_cell)/available)
                rng_id=f'{ds}|cell_repeat={rep}'
                thin_seed=int((THINNING_SEED+stable_hash(f'{rng_id}|{donor}'))%(2**32-1))
                thin,thin_lib=run.thin_union(union[:take].tocsr(),lib[:take],p,thin_seed)
                if i in (0,127,255) and rep==10:
                    independent,ind_lib=prep.thin_union(union[:take].tocsr(),lib[:take],p,thin_seed)
                    np.testing.assert_array_equal(ind_lib,thin_lib)
                    assert (independent!=thin).nnz==0
                masks={'global':np.ones(take,bool),'local_T4_naive':cov[:take]=='T4_naive',
                    'local_CytoT_GZMHplus':cov[:take]=='CytoT_GZMH+','local_cM':author[:take]=='cM'}
                for m,mask in masks.items():
                    n=int(mask.sum());cells[m][rep,a,i]=n;abundance[m][rep,a,i]=n/take
                    if n:
                        b=bases[m];means[m][rep,a,i]=project_mean(thin[mask].tocsr(),thin_lib[mask],b['pos'],b['mean'],b['sd'],b['loadings'])
                for c,ct in enumerate(CELL_TYPES_S3):genes[rep,a,i,c,mapped]=pseudobulk_logcpm(thin,thin_lib,author[:take]==ct,gene_pos)
                zscore=(genes[rep,a,i,CELL_TYPES_S3.index('cM')].astype(float)-std.pilot_cM_logCPM_mean.to_numpy())/std.pilot_cM_logCPM_sd.to_numpy()
                record=meta.to_dict();record.update(dataset_id=ds,repeat=rep,global_cells=take,cells_cM=int(masks['local_cM'].sum()),
                    fraction_T4_naive=float(masks['local_T4_naive'].mean()),fraction_CytoT_GZMHplus=float(masks['local_CytoT_GZMHplus'].mean()),
                    fraction_cM=float(masks['local_cM'].mean()),module_Up_Pan=run.nanmean_safe(zscore[up_pan]),
                    module_Up_Monocyte=run.nanmean_safe(zscore[up_mono]),achieved_mean_UMI=float(thin_lib.mean()),under_depth=available<d.U_UMI_per_cell-1e-8)
                bio.append(record)
                realizations.append(dict(dataset_id=ds,repeat=rep,donor_id=donor,cells=take,target_U=d.U_UMI_per_cell,
                    under_cell_capacity=take<d.S_cells_per_donor,full_mean_UMI_selected_cells=available,
                    thinning_probability=p,achieved_mean_UMI=float(thin_lib.mean()),under_depth=available<d.U_UMI_per_cell-1e-8,
                    cells_T4_naive=int(masks['local_T4_naive'].sum()),cells_CytoT_GZMHplus=int(masks['local_CytoT_GZMHplus'].sum()),cells_cM=int(masks['local_cM'].sum())))
                add=np.bincount(np.asarray(thin_lib,dtype=np.int64));key=(ds,rep)
                previous_hist=hist.get(key,np.zeros(1,np.int64))
                if len(previous_hist)<len(add):previous_hist=np.pad(previous_hist,(0,len(add)-len(previous_hist)))
                previous_hist[:len(add)]+=add;hist[key]=previous_hist
                remainder=(thin_lib-np.asarray(thin.sum(axis=1)).ravel()).astype(np.int64)
                completion_seed=int(stable_hash(f'SLE_EDGER_OTHER_V1|{rng_id}|{donor}')%(2**32-1))
                pb=np.zeros((len(CELL_TYPES_S3),raw.shape[1]),np.int64)
                pb[:,outside]=prep.conditional_complete(other[:take],remainder,codes[:take],len(CELL_TYPES_S3),completion_seed)
                pb[:,union_index]=np.vstack([np.asarray(thin[codes[:take]==c].sum(axis=0)).ravel().astype(np.int64) for c in range(len(CELL_TYPES_S3))])
                assert pb.min()>=0 and pb.max()<2**31
                libraries=pb.sum(axis=1)
                np.testing.assert_array_equal(libraries,np.bincount(codes[:take],weights=thin_lib,minlength=len(CELL_TYPES_S3)).astype(np.int64))
                got=np.log1p(1e6*pb[:,gene_raw]/np.maximum(libraries[:,None],1)).astype(np.float32)
                ncells=np.bincount(codes[:take],minlength=len(CELL_TYPES_S3));got[ncells==0]=np.nan
                np.testing.assert_allclose(got,genes[rep,a,i][:,mapped],atol=1e-6,rtol=1e-6,equal_nan=True)
                replays.append(dict(donor_id=donor,repeat=rep,dataset_id=ds,max_logCPM_error=float(np.nanmax(np.abs(got-genes[rep,a,i][:,mapped])))))
                slot=ri[ds,rep];counts[slot,i]=pb
                for c,ct in enumerate(CELL_TYPES_S3):metadata.append(dict(run_id=new_runs.iloc[slot].run_id,dataset_id=ds,repeat=rep,
                    donor_id=donor,cell_type=ct,n_cells=int(ncells[c]),all_gene_library=int(libraries[c])))
        if (i+1)%8==0 or i+1==len(target):print(f'Combined extension: {i+1}/256 donors; 3 arms x 10 new repeats',flush=True)
    np.testing.assert_array_equal(np.sort(np.concatenate(seen_rows)),qc_rows)
    del raw,counts;gc.collect()
    np.testing.assert_array_equal(genes[:10],previous[:,old_indices])
    np.savez_compressed(OUT/'GENE_CHECKPOINT.npz',values=genes,datasets=np.array(datasets),donor_ids=target.donor_id.to_numpy(str),
        genes=gene_names,mapped=mapped,cell_types=np.array(CELL_TYPES_S3))
    payload=dict(datasets=np.array(datasets),donor_ids=target.donor_id.to_numpy(str))
    for m in run.MODES:payload.update({m+'__mean':means[m],m+'__cells':cells[m],m+'__abundance':abundance[m]})
    np.savez_compressed(OUT/'FACTOR_CHECKPOINT.npz',**payload)
    pd.DataFrame(bio).to_csv(OUT/'DONOR_BIOLOGY_SUMMARIES.csv',index=False)
    pd.DataFrame(realizations).to_csv(OUT/'DATASET_REALIZATION_BY_DONOR.csv',index=False)
    pd.DataFrame(replays).to_csv(EXT/'PSEUDOBULK_REPLAY_AUDIT.csv',index=False)
    pooled=pd.read_csv(OLD/'POOLED_CELL_UMI_METRICS.csv');poolrows=pooled[pooled.dataset_id.isin(designs.dataset_id)].to_dict('records')
    for (ds,rep),h in hist.items():
        n=int(h.sum());cum=np.cumsum(h)
        median=(np.searchsorted(cum,(n-1)//2+1)+np.searchsorted(cum,n//2+1))/2
        total=int(h@np.arange(len(h),dtype=np.int64))
        poolrows.append(dict(dataset_id=ds,repeat=rep,cells=n,total_UMI=total,mean_UMI=total/n,pooled_cell_median_UMI=median))
    pd.DataFrame(poolrows).to_csv(OUT/'POOLED_CELL_UMI_METRICS.csv',index=False)
    for base in [EXT,DE]:
        for n in ['FEATURES.csv','COUNT_MATRIX_FORMAT.json','COHORT_SCOPE_AUDIT.csv']:
            shutil.copy2(OLD/'de'/n,base/n)
    pd.DataFrame(metadata).to_csv(EXT/'SAMPLE_AVAILABILITY.csv',index=False)
    old_samples=pd.read_csv(OLD/'de/SAMPLE_AVAILABILITY.csv',dtype={'donor_id':str})
    reused_runs=pd.read_csv(DE/'RUN_MANIFEST.csv');oldids=reused_runs[reused_runs['repeat'].lt(10)].run_id
    pd.concat([old_samples[old_samples.run_id.isin(oldids)],pd.DataFrame(metadata)],ignore_index=True).to_csv(DE/'SAMPLE_AVAILABILITY.csv',index=False)
    shape=(len(new_runs),256,len(CELL_TYPES_S3),len(raw_ids))
    counts=np.memmap(work,dtype=np.int32,mode='r',shape=shape)
    for a,r in enumerate(new_runs.itertuples()):
        for c,ct in enumerate(CELL_TYPES_S3):
            with gzip.open(EXT/'counts'/f'{r.run_id}__{ct}.int32.gz','wb',compresslevel=3) as f:
                f.write(np.ascontiguousarray(counts[a,:,c,:],dtype='<i4').tobytes())
        print('Saved new count run:',r.run_id,flush=True)
    json_out(OUT/'MATERIALIZATION_STATUS.json',dict(status='PASS',donors=256,first_ten_repeats_exactly_reused=True,
        new_runs=30,repeats=20,scope_unchanged=True,conditional_completion_replay_max_error=max(x['max_logCPM_error'] for x in replays)))
    print('PASS: all new counts, libraries, factors and fixed-gene expressions validated',flush=True)
