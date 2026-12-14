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
