"""Tests for the supplemental threshold planning and retention contracts."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_sle_threshold_plan import exact_grid
from run_sle_reads_aware_planning import umi_to_reads
from run_sle_threshold_retention import fixed_biology_inputs, interval, direction_ok
from sle_four_arm_core import strict_nrmse
from run_sle_step9_one_time_validation import thin_union


class FakeEvaluator:
    def ri(self,mode,s,u):
        return min(np.sqrt(s*u)/1000,1.)*(1. if mode=="global" else .8)
    def asymptotic_ri(self,mode,u):
        return 1. if mode=="global" else .8
    def ri_vector(self,s,u):
        return {m:self.ri(m,s,u) for m in ("global","local_T4_naive","local_CytoT_GZMHplus","local_cM")}


class ThresholdTests(unittest.TestCase):
    def test_exact_grid_matches_known_monotone_solution(self):
        bridge={"u_infinity":3830.,"k_half_reads_per_cell":6426.}
        old={"S_cells_per_donor":2250,"U_UMI_per_cell":250.,
             "R_raw_GEX_read_pairs_per_cell":float(umi_to_reads(250.,3830.,6426.))}
        designs,audit=exact_grid(FakeEvaluator(),old,bridge)
        self.assertEqual(len(designs),9)
        for row in designs.itertuples():
            demand=max(row.tau_G,row.tau_L/.8)
            self.assertEqual(row.S_cells_per_donor,int(round((demand*1000)**2/250)))
            self.assertAlmostEqual(row.U_UMI_per_cell,250.,places=5)
            self.assertLessEqual(row.budget_fraction_of_original,1.+1e-9)
        self.assertTrue((designs.loc[designs.tau_L.eq(.6),"dataset_id"]=="D_PRIMARY_SELECTED").all())

    def test_fixed_weights_are_full_not_arm_counts(self):
        frame=pd.DataFrame({"global_cells":[10,10],"cells_cM":[2,3],
                            "fraction_T4_naive":[.2,.3],"fraction_cM":[.2,.3],
                            "fraction_CytoT_GZMHplus":[.1,.2],"module_Up_Pan":[0.,1.],"module_Up_Monocyte":[1.,2.]})
        full=frame.copy(); full["global_cells"]=[100,400]; full["cells_cM"]=[25,80]
        result=fixed_biology_inputs(frame,full)
        np.testing.assert_array_equal(result["BIO1_NAIVE_CD4"][1],[100,400])
        np.testing.assert_array_equal(result["BIO4_CM_UP_PAN"][1],[25,80])
        np.testing.assert_array_equal(result["BIO6_IFN_NAIVE_LINK_PAN"][1],frame.fraction_T4_naive)
        np.testing.assert_array_equal(frame.global_cells,[10,10])

    def test_incomplete_intervals_are_not_silently_reported(self):
        values=np.r_[np.ones(949),np.full(51,np.nan)]
        n,lo,hi=interval(values)
        self.assertEqual(n,949); self.assertTrue(np.isnan(lo)); self.assertTrue(np.isnan(hi))
        n,lo,hi=interval(np.r_[np.ones(950),np.full(50,np.nan)])
        self.assertEqual((n,lo,hi),(950,1.,1.))

    def test_missing_fixed_panel_effect_invalidates_nrmse(self):
        self.assertTrue(np.isnan(strict_nrmse([1.,np.nan],[1.,2.],[True,True])))
        self.assertEqual(strict_nrmse([1.,np.nan],[1.,2.],[True,False]),0.)

    def test_direction_is_not_significance_or_magnitude_preservation(self):
        self.assertTrue(direction_ok(1e-10,"BIO4_CM_UP_PAN"))
        self.assertFalse(direction_ok(np.nan,"BIO4_CM_UP_PAN"))
        self.assertFalse(direction_ok(0.,"BIO1_NAIVE_CD4"))
        self.assertTrue(direction_ok(-1.,"BIO1_NAIVE_CD4"))

    def test_historical_thinning_reproducible_and_bounded(self):
        counts=sp.csr_matrix([[100,200,0],[50,100,150]],dtype=np.float32)
        libs=np.array([600.,800.])
        a,la=thin_union(counts,libs,.5,42); b,lb=thin_union(counts,libs,.5,42)
        np.testing.assert_array_equal(a.toarray(),b.toarray()); np.testing.assert_array_equal(la,lb)
        self.assertTrue(np.all(a.toarray()<=counts.toarray()))
        self.assertTrue(np.all(la<=libs)); self.assertTrue(np.all(la>0))


if __name__=="__main__":
    unittest.main()
