def analyze(out):
    protocol=checked_protocol(out); verify_execution(out)
    if (out/"ANALYSIS_STATUS.json").exists():
        raise FileExistsError("Completed analysis is immutable")
    target=pd.read_csv(out/"TARGET_DONORS.csv",dtype={"donor_id":str}).sort_values("donor_id").reset_index(drop=True)
    designs=pd.read_csv(out/"THRESHOLD_DESIGNS.csv")
    entries=pd.read_csv(out/"EVALUATION_UNIVERSE_LOCK.csv"); panel=entries.in_primary_panel.to_numpy(bool)
    with np.load(out/"GENE_CHECKPOINT.npz",allow_pickle=False) as z:
        genes=z["values"]; datasets=z["datasets"].astype(str).tolist(); mapped=z["mapped"]
        gene_lookup={g:j for j,g in enumerate(z["genes"].astype(str))}
        np.testing.assert_array_equal(z["donor_ids"].astype(str),target.donor_id)
    f=np.load(out/"FACTOR_CHECKPOINT.npz",allow_pickle=False)
    np.testing.assert_array_equal(f["datasets"].astype(str),datasets)
    dfull=datasets.index(FULL); dprimary=datasets.index(PRIMARY); nd=len(datasets)
    all_bio=pd.read_csv(out/"DONOR_BIOLOGY_SUMMARIES.csv",dtype={"donor_id":str})
    bio={(r,d):all_bio[all_bio.repeat.eq(r)&all_bio.dataset_id.eq(d)].sort_values("donor_id").reset_index(drop=True)
         for r in range(REPEATS) for d in datasets}
    for b in bio.values():
        np.testing.assert_array_equal(b.donor_id,target.donor_id)
    full_weights=bio[0,FULL].global_cells.to_numpy(float)
    manifest=pd.read_csv(MANIFEST,dtype={"donor_id":str})
    models,age_mean,age_sd,keep,_=reconstruct_pilot_models(manifest,BASE/"step5_disease_mi")
    nuisance=nuisance_raw(target,age_mean,age_sd)[0][:,keep]
    y=target.disease.astype(str).eq(SLE).to_numpy(int)
    coords={}; scores={}; mi=np.empty((REPEATS,nd,len(MODES)))
    auc=np.empty((REPEATS,nd,len(MODES))); i_infty={}
    for m,mode in enumerate(MODES):
        with np.load(protocol["source_paths"]["contract_"+mode],allow_pickle=True) as z:
            i_infty[mode]=float(z["I_infinity"][0])
        coords[mode]=[]; scores[mode]=np.empty((REPEATS,nd,len(target)))
        for r in range(REPEATS):
            current=[]
            for a,d in enumerate(datasets):
                h=disease_coordinates(mode,f[mode+"__mean"][r,a],f[mode+"__cells"][r,a],f[mode+"__abundance"][r,a],models[mode])
                score=fixed_disease_score(mode,f[mode+"__mean"][r,a],f[mode+"__cells"][r,a],f[mode+"__abundance"][r,a],nuisance,models[mode])
                current.append(h); scores[mode][r,a]=score
                mi[r,a,m]=information_from_rho(multivariate_plugin_rho(h,target,models[mode]))
                auc[r,a,m]=roc_auc_score(y,score)
            coords[mode].append(np.asarray(current))
        coords[mode]=np.asarray(coords[mode])
    old=pd.read_csv(protocol["source_paths"]["old_RI"])
    replay=[]
    for a,d in [(dprimary,PRIMARY),(dfull,FULL)]:
        for m,mode in enumerate(MODES):
            old_i=float(old.loc[old.dataset_id.eq(d)&old["mode"].eq(mode),"I_observed"].iloc[0])
            np.testing.assert_allclose(mi[0,a,m],old_i,atol=1e-7,rtol=1e-6)
            replay.append({"check":d+"_"+mode+"_I","absolute_difference":abs(mi[0,a,m]-old_i)})
    ev=evaluator()
    realization=pd.read_csv(out/"DATASET_REALIZATION_BY_DONOR.csv")
    predicted={}; representative=[]
    for r in range(REPEATS):
        for a,d in enumerate(datasets):
            if d==FULL:
                sf=bio[r,d].global_cells.to_numpy(); uf=bio[r,d].achieved_mean_UMI.to_numpy()
            else:
                sub=realization[realization.repeat.eq(r)&realization.dataset_id.eq(d)]
                sf=sub.cells.to_numpy(); uf=sub.achieved_mean_UMI.to_numpy()
            srep=float(np.median(sf)); uraw=float(np.median(uf)); urep=float(np.clip(uraw,U_MIN,U_MAX))
            predicted[r,d]=ev.ri_vector(srep,urep)
            representative.append({"dataset_id":d,"repeat":r,"S_median":srep,"U_median_raw":uraw,
                                   "U_for_model":urep,"U_clipped_to_trusted_range":abs(uraw-urep)>1e-8,
                                   "note":"median-resource approximation; not exact donor-specific prediction"})
    pd.DataFrame(representative).to_csv(out/"RMT_REPRESENTATIVE_DESIGNS.csv",index=False)
    effect_rows=[]; metric_rows=[]; sentinel_rows=[]; information_rows=[]; boot_summary=[]
    effects=np.empty((REPEATS,nd,len(entries))); pvals=np.empty_like(effects)
    sentinel=np.empty((REPEATS,nd,len(ENDPOINTS)))
    fixed_inputs={}
    for r in range(REPEATS):
        for a,d in enumerate(datasets):
            effects[r,a],pvals[r,a]=effect_vectors(genes[r,a],full_weights,target,entries,mapped,gene_lookup)
            fixed_inputs[r,d]=fixed_biology_inputs(bio[r,d],bio[r,FULL])
            original_inputs=primary_biology_values(d,{d:bio[r,d]})
            for e,ep in enumerate(ENDPOINTS):
                fits,value=endpoint_estimate(ep,fixed_inputs[r,d][ep],target); sentinel[r,a,e]=value
                _,legacy=endpoint_estimate(ep,original_inputs[ep],target)
                for fit in fits:
                    sentinel_rows.append({"dataset_id":d,"repeat":r,"endpoint_id":ep,"weighting":"fixed_Full_donor_weights",**fit})
                sentinel_rows.append({"dataset_id":d,"repeat":r,"endpoint_id":ep,"weighting":"legacy_arm_specific_weights",
                                      "stratum":"meta_legacy","estimate":legacy})
    for r in range(REPEATS):
        for a,d in enumerate(datasets):
            metrics=panel_metrics(effects[r,a],pvals[r,a],effects[r,dfull],pvals[r,dfull],panel)
            valid=panel&np.isfinite(effects[r,a])&np.isfinite(effects[r,dfull])
            metrics["NRMSE_available_panel_secondary"]=strict_nrmse(effects[r,a],effects[r,dfull],valid)
            legacy,lp=effect_vectors(genes[r,a],bio[r,d].global_cells.to_numpy(float),target,entries,mapped,gene_lookup)
            lfull,lfp=effect_vectors(genes[r,dfull],bio[r,FULL].global_cells.to_numpy(float),target,entries,mapped,gene_lookup)
            metrics["NRMSE_legacy_arm_specific_weights"]=strict_nrmse(legacy,lfull,panel)
            metric_rows.append({"dataset_id":d,"repeat":r,**metrics,
                                "sentinel_directions_retained":sum(direction_ok(sentinel[r,a,e],ep) for e,ep in enumerate(ENDPOINTS))})
            er=entries.copy(); er["dataset_id"]=d; er["repeat"]=r; er["estimate_fixed_Full_weights"]=effects[r,a]
            er["p_fixed_Full_weights"]=pvals[r,a]; er["reference_effect_fixed_Full_weights"]=effects[r,dfull]
            er["estimate_legacy_weights"]=legacy; effect_rows.append(er)
            for m,mode in enumerate(MODES):
                denom=mi[r,dfull,m]
                information_rows.append({"dataset_id":d,"repeat":r,"mode":mode,
                    "I_observed_plugin":mi[r,a,m],"I_Full_observed_plugin":denom,"I_infinity_frozen":i_infty[mode],
                    "observed_RI_infinity_normalized_proxy":mi[r,a,m]/i_infty[mode],
                    "observed_retention_vs_Full":mi[r,a,m]/denom if denom>=.02 else np.nan,
                    "model_RI_representative_infinity_normalized":predicted[r,d][mode],
                    "model_retention_representative_vs_Full":predicted[r,d][mode]/predicted[r,FULL][mode],
                    "fixed_pilot_score_AUC":auc[r,a,m],"fixed_pilot_score_AUC_Full":auc[r,dfull,m],
                    "fixed_pilot_score_AUC_difference_from_Full":auc[r,a,m]-auc[r,dfull,m],
                    "fixed_pilot_score_Pearson_to_Full":float(np.corrcoef(scores[mode][r,a],scores[mode][r,dfull])[0,1]),
                    "local_donors_below_5_cells":int((f[mode+"__cells"][r,a]<5).sum()) if mode!="global" else 0})
    pd.DataFrame(replay).to_csv(out/"INFORMATION_REPLAY_AUDIT.csv",index=False)
    pd.DataFrame(metric_rows).to_csv(out/"DISEASE_EFFECT_METRICS.csv",index=False)
    pd.concat(effect_rows,ignore_index=True).to_csv(out/"GENE_EFFECTS_ALL_REPEATS.csv",index=False)
    pd.DataFrame(sentinel_rows).to_csv(out/"BIOLOGICAL_SENTINEL_EFFECTS.csv",index=False)
    pd.DataFrame(information_rows).to_csv(out/"INFORMATION_AND_FIXED_SCORE_METRICS.csv",index=False)
    score_payload={"datasets":np.asarray(datasets),"donor_ids":target.donor_id.to_numpy(str)}
    score_payload.update({m:scores[m] for m in MODES})
    np.savez_compressed(out/"DONOR_FIXED_SCORES.npz",**score_payload)
    indices=np.asarray(list(stratified_indices(target,BOOTSTRAPS,BOOTSTRAP_SEED)))
    info_intervals=[]; sentinel_intervals=[]; gene_intervals=[]
    for r in ASSIGNED_REPEATS:
        log(f"Paired donor bootstrap for cell/thinning repeat {r+1}/{REPEATS}")
        bmi=np.full((BOOTSTRAPS,nd,len(MODES)),np.nan)
        bauc=np.full_like(bmi,np.nan)
        bsent=np.full((BOOTSTRAPS,nd,len(ENDPOINTS)),np.nan)
        bnrmse=np.full((BOOTSTRAPS,nd),np.nan)
        for b,index in enumerate(indices):
            frame=target.iloc[index].reset_index(drop=True)
            yb=y[index]
            full_effect=effect_vectors(genes[r,dfull,index],full_weights[index],frame,entries,mapped,gene_lookup,with_p=False)[0]
            for a,d in enumerate(datasets):
                fit=full_effect if a==dfull else effect_vectors(genes[r,a,index],full_weights[index],frame,entries,mapped,gene_lookup,with_p=False)[0]
                bnrmse[b,a]=strict_nrmse(fit,full_effect,panel)
                for m,mode in enumerate(MODES):
                    try:
                        bmi[b,a,m]=information_from_rho(multivariate_plugin_rho(coords[mode][r,a,index],frame,models[mode]))
                        bauc[b,a,m]=roc_auc_score(yb,scores[mode][r,a,index])
                    except (ValueError,np.linalg.LinAlgError):
                        pass
                for e,ep in enumerate(ENDPOINTS):
                    x,w,kind=fixed_inputs[r,d][ep]
                    try:
                        _,bsent[b,a,e]=endpoint_estimate(ep,(x[index],w[index],kind),frame)
                    except (ValueError,RuntimeError,np.linalg.LinAlgError):
                        pass
            if (b+1)%100==0:
                log(f"Cell repeat {r+1}: donor bootstrap {b+1}/{BOOTSTRAPS}")
        np.savez_compressed(out/f"PAIRED_DONOR_BOOTSTRAP_REPEAT_{r}.npz",indices=indices,
                            datasets=np.asarray(datasets),modes=np.asarray(MODES),endpoints=np.asarray(ENDPOINTS),
                            I=bmi,AUC=bauc,sentinel_effects=bsent,NRMSE=bnrmse)
        for a,d in enumerate(datasets):
            n,lo,hi=interval(bnrmse[:,a])
            ndiff,dlo,dhi=interval(bnrmse[:,a]-bnrmse[:,dprimary])
            gene_intervals.append({"dataset_id":d,"repeat":r,"valid_bootstraps":n,"NRMSE_CI95_low":lo,"NRMSE_CI95_high":hi,
                                   "paired_difference_from_original_valid":ndiff,"difference_from_original_CI95_low":dlo,"difference_from_original_CI95_high":dhi})
            for m,mode in enumerate(MODES):
                den=bmi[:,dfull,m]; ret=np.divide(bmi[:,a,m],den,out=np.full(BOOTSTRAPS,np.nan),where=den>=.02)
                n,lo,hi=interval(ret); na,alo,ahi=interval(bauc[:,a,m]-bauc[:,dfull,m])
                nr,rlo,rhi=interval(bmi[:,a,m]/i_infty[mode])
                npair,plo,phi=interval(np.divide(bmi[:,a,m]-bmi[:,dprimary,m],den,out=np.full(BOOTSTRAPS,np.nan),where=den>=.02))
                info_intervals.append({"dataset_id":d,"repeat":r,"mode":mode,"retention_valid_bootstraps":n,
                    "retention_vs_Full_CI95_low":lo,"retention_vs_Full_CI95_high":hi,
                    "infinity_RI_proxy_valid_bootstraps":nr,"infinity_RI_proxy_CI95_low":rlo,"infinity_RI_proxy_CI95_high":rhi,
                    "AUC_difference_valid_bootstraps":na,"AUC_difference_from_Full_CI95_low":alo,"AUC_difference_from_Full_CI95_high":ahi,
                    "retention_difference_from_original_valid":npair,"retention_difference_from_original_CI95_low":plo,"retention_difference_from_original_CI95_high":phi})
            for e,ep in enumerate(ENDPOINTS):
                n,lo,hi=interval(bsent[:,a,e]-bsent[:,dfull,e]); ne,elo,ehi=interval(bsent[:,a,e])
                sentinel_intervals.append({"dataset_id":d,"repeat":r,"endpoint_id":ep,"estimate":sentinel[r,a,e],
                    "Full_estimate":sentinel[r,dfull,e],"difference_from_Full":sentinel[r,a,e]-sentinel[r,dfull,e],
                    "expected_direction":EXPECTED[ep],"expected_direction_retained":direction_ok(sentinel[r,a,e],ep),
                    "valid_paired_bootstraps":n,"difference_from_Full_CI95_low":lo,"difference_from_Full_CI95_high":hi,
                    "estimate_valid_bootstraps":ne,"estimate_CI95_low":elo,"estimate_CI95_high":ehi})
    pd.DataFrame(info_intervals).to_csv(out/"INFORMATION_PAIRED_INTERVALS.csv",index=False)
    pd.DataFrame(sentinel_intervals).to_csv(out/"BIOLOGICAL_RETENTION_PAIRED_INTERVALS.csv",index=False)
    pd.DataFrame(gene_intervals).to_csv(out/"DISEASE_EFFECT_PAIRED_INTERVALS.csv",index=False)
    json_out(out/"ANALYSIS_STATUS.json",{"status":"COMPLETE_EXPLORATORY_RETENTION_ANALYSIS","cell_repeats":REPEATS,
                                         "paired_donor_bootstraps_per_repeat":BOOTSTRAPS,"historical_information_replay":True,
                                         "no_formal_noninferiority_or_all_information_retained_claim":True})
    log("All retention and paired uncertainty outputs saved.")
