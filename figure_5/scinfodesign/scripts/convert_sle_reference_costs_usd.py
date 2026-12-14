#!/usr/bin/env python3
"""Convert the current SLE deliverable to USD without changing designs/results.

Use the 2021 annual-average reference rate, contemporaneous with scPower's
publication. Original EUR results and plots are preserved in output311/309.
"""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import csv, hashlib, json, re, shutil, subprocess
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from urllib.request import urlopen, Request
import revise_sle_cost_contours_multimetric as original

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'scinfodesign/outputs'
SOURCE=BASE/'311_sle_cost_contours_multimetric'
TABLE_SOURCE=BASE/'309_sle_current_designs_only'
OUT=BASE/'312_sle_reference_costs_USD'
FIG=OUT/'figures'
FX=1.1827
A=original.plot.A*FX
B=original.plot.B*FX
URL='https://www.bundesbank.de/resource/blob/887240/78bb252197856c3085ff0467e1caf36e/mL/2022-03-15-12-39-09-wechselkursstatistik-data.pdf'
API_URL='https://data-api.ecb.europa.eu/service/data/EXR/A.USD.EUR.SP00.A?startPeriod=2021&endPeriod=2021&format=csvdata'
MODEL_COLUMNS=['S_cells_per_donor','U_UMI_per_cell','R_read_pairs_per_cell','planned_read_pairs',
    'predicted_RI_global','predicted_RI_local_T4_naive','predicted_RI_local_CytoT_GZMHplus','predicted_RI_local_cM']
MAIN_IDS=set(original.designs().dataset_id)

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def convert_frame(f):
    """Convert only explicitly monetary fields, never ratios or resource units."""
    f=f.copy();rename={}
    for col in f.columns:
        if col.endswith('_EUR'):
            f[col]=pd.to_numeric(f[col],errors='raise')*FX
            rename[col]=col[:-4]+'_USD'
        elif col in ['scenario_a','scenario_b']:
            f[col]=pd.to_numeric(f[col],errors='raise')*FX
            rename[col]='scenario_a_USD_per_cell' if col=='scenario_a' else 'scenario_b_USD_per_read_pair'
    return f.rename(columns=rename)

def convert_csv_strings(src,dest):
    """Preserve every nonmonetary field's literal precision."""
    with src.open(newline='') as h:
        reader=csv.DictReader(h);columns=reader.fieldnames;rows=list(reader)
    rename={c:c[:-4]+'_USD' for c in columns if c.endswith('_EUR')}
    for c,unit in [('scenario_a','cell'),('scenario_b','read_pair')]:
        if c in columns:rename[c]=f'{c}_USD_per_{unit}'
    with dest.open('w',newline='') as h:
        writer=csv.DictWriter(h,fieldnames=[rename.get(c,c) for c in columns]);writer.writeheader()
        for row in rows:
            writer.writerow({rename.get(c,c):(repr(float(v)*FX) if c in rename and v else v) for c,v in row.items()})

def source_and_tables():
    (OUT/'provenance').mkdir(exist_ok=True)
    evidence=OUT/'provenance/ECB_USD_per_EUR_annual_average_2021.csv'
    if not evidence.exists():
        with urlopen(Request(API_URL,headers={'User-Agent':'Mozilla/5.0'}),timeout=30) as response:content=response.read()
        assert content.startswith(b'KEY,')
        evidence.write_bytes(content)
    evidence_frame=pd.read_csv(evidence)
    assert len(evidence_frame)==1 and int(evidence_frame.TIME_PERIOD.iloc[0])==2021
    exact=float(evidence_frame.OBS_VALUE.iloc[0]);assert round(exact,4)==FX
    fx=dict(rate_USD_per_EUR=FX,period='2021 annual average',source='Deutsche Bundesbank, Exchange rate statistics, March 2022',
        source_date='2022-03-15',source_URL=URL,source_PDF_page=26,reason='Publication-year reference conversion for scPower (2021), not current US pricing',
        retrieved_at_UTC=datetime.now(timezone.utc).isoformat(),
        primary_machine_readable_evidence_URL=API_URL,evidence_file=str(evidence.relative_to(OUT)),
        evidence_sha256=sha(evidence),ECB_unrounded_rate=exact,rounding='Four decimal places, matching the published Bundesbank table',
        operation='Multiply every monetary coefficient and amount by the same positive constant; no inflation adjustment',
        design_information_model_and_biology_changed=False)
    (OUT/'CURRENCY_CONVERSION.json').write_text(json.dumps(fx,indent=2)+'\n')
    for p in SOURCE.glob('*.csv'):
        frame=pd.read_csv(p)
        if any(c.endswith('_EUR') or c in ['scenario_a','scenario_b'] for c in frame):
            convert_csv_strings(p,OUT/p.name)
        else:shutil.copy2(p,OUT/p.name)
    # The main comparison follows the current three-strategy scope, not the
    # older four-allocation version. Grid and price sensitivities keep all cases.
    for name in ['TABLE_S4_MAIN_DESIGNS_TEN_REPEATS.csv','TABLE_S4_PILOT_SELECTED_FULL.csv',
        'MAIN_DESIGN_RESULTS_TEN_REPEATS.csv','THRESHOLD_DESIGNS.csv',
        'MAIN_FEASIBLE_COST_FRONTIER.csv','NEAR_OPTIMAL_COST_FRONTIER_BANDS.csv',
        'THRESHOLD_GRID_RESULTS_THREE_REPEATS.csv','PRICE_SENSITIVITY_RESULTS_THREE_REPEATS.csv',
        'TABLE_S6_INFORMATION_TEN_REPEATS_SUMMARY.csv','TABLE_S6_INFORMATION_TEN_REPEATS_DETAIL.csv']:
        f=pd.read_csv(TABLE_SOURCE/name)
        if name in ['TABLE_S4_MAIN_DESIGNS_TEN_REPEATS.csv','MAIN_DESIGN_RESULTS_TEN_REPEATS.csv',
            'THRESHOLD_DESIGNS.csv','TABLE_S6_INFORMATION_TEN_REPEATS_SUMMARY.csv','TABLE_S6_INFORMATION_TEN_REPEATS_DETAIL.csv']:
            f=f[f.dataset_id.isin(MAIN_IDS|{original.FULL})].copy()
        f=convert_frame(f)
        if 'threshold_id' in f:
            f['strategy']=f.threshold_id.map(original.NAMES).fillna(f.threshold_id)
        f.to_csv(OUT/name,index=False)
    old=json.loads((TABLE_SOURCE/'COST_MODEL_LOCK.json').read_text())
    cost={k:v for k,v in old.items() if k not in ['version','locked_at_utc','a_EUR_per_effective_cell',
        'b_EUR_per_raw_GEX_read_pair','reference_parameters','sensitivities']}
    cost.update(version='SLE_REFERENCE_COST_USD_CONVERSION_V1',currency='USD',
        a_USD_per_effective_cell=A,b_USD_per_raw_GEX_read_pair=B,
        reference_parameters=dict(kit_price_USD=5600*FX,reactions_per_kit=6,reference_cells_per_reaction=20000,
            flowcell_price_USD=14032*FX,reference_read_capacity=4.1e9),
        sensitivities=[dict(scenario=s['scenario'],a_USD_per_effective_cell=s['a']*FX,
            b_USD_per_raw_GEX_read_pair=s['b']*FX) for s in old['sensitivities']],
        currency_conversion=fx,source_EUR_manifest=str(TABLE_SOURCE/'COST_MODEL_LOCK.json'))
    (OUT/'COST_MODEL_LOCK_USD.json').write_text(json.dumps(cost,indent=2)+'\n')
    shutil.copy2(TABLE_SOURCE/'TARGET_DONORS.csv',OUT/'TARGET_DONORS.csv')
    return original.designs()

def currency_save(fig,name):
    # Reuse the established native plot so typography, shape and the biological
    # six-metric display remain unchanged. Replace only monetary annotations.
    if name=='Panel_C_minimum_cost':
        for ax in fig.axes:
            for t in ax.texts:
                text=t.get_text()
                if text.startswith('€'):
                    value=float(text[1:-1])*1000
                    t.set_text(f'${value*FX/1000:.1f}k')
    if name=='Panel_D_cost_and_multimetric':
        ax=fig.axes[0]
        ax.set_xlim(0,19*FX);ax.set_xticks([0,5,10,15,20])
        ax.set_xlabel('Reference cost (kUSD)',fontsize=8.5,labelpad=4)
        for t in ax.texts:
            if t.get_text().startswith('Same planned cost:'):
                t.set_text(f'Same planned cost: ${16527.93646992685*FX:,.0f}')
    original.plot.save(fig,name)

def figures(d):
    original.OUT=OUT;original.FIG=FIG;original.PREVIOUS=SOURCE
    original.plot.OUT=OUT;original.plot.FIG=FIG;original.plot.style();original.save=currency_save
    # C is evaluated in its original price basis: scaling both coefficients
    # gives exactly the same geometric contours. Converted source CSVs follow.
    original.panel_c(d)
    raw=pd.read_csv(SOURCE/'MULTIMETRIC_PER_REPEAT.csv')
    summary=pd.read_csv(SOURCE/'MULTIMETRIC_MEAN_SD.csv')
    display_d=d.copy()
    # Adapter for the old plotting function's internal field names only.
    for c in ['cost_EUR','prep_cost_EUR','sequencing_cost_EUR']:display_d[c]*=FX
    original.panel_d(display_d,raw,summary)
    for p in FIG.glob('*.csv'):
        convert_csv_strings(SOURCE/'figures'/p.name,p)
    for p in (SOURCE/'figures').glob('Figure_S_*'):
        if p.suffix in ['.pdf','.png','.svg']:shutil.copy2(p,FIG/p.name)
    original.compose();original.export_ppt()
    for ext in ['pdf','png']:
        shutil.copy2(FIG/f'Figure_5_SLE_multimetric.{ext}',FIG/f'Figure_5_SLE_USD.{ext}')
    shutil.copy2(FIG/'Figure_5_SLE_multimetric_preview.png',FIG/'Figure_5_SLE_USD_preview.png')
    ppt=OUT/'pptx/Figure_5_SLE_multimetric_editable_panels.pptx'
    ppt.rename(ppt.with_name('Figure_5_SLE_USD_editable_panels.pptx'))

def documents(d):
    usd=convert_frame(d);primary=usd[usd.strategy.eq('RMT')].iloc[0]
    caption=(SOURCE/'Figure_5_caption.tex').read_text()
    caption=caption.replace('Preparation and sequencing cost allocation and six comparisons',
        'Preparation and sequencing cost allocation (USD) and six comparisons')
    (OUT/'Figure_5_caption.tex').write_text(caption)
    methods=(TABLE_SOURCE/'Methods_current_designs.tex').read_text()
    methods=methods.replace(r'a=\frac{5600}{6\times20000},\quad',r'a=\frac{6623.12}{6\times20000},\quad')
    methods=methods.replace(r'b=\frac{14032}{4.1\times10^9}.',r'b=\frac{16595.6464}{4.1\times10^9}.')
    methods=methods.replace('and costs are expressed in reference EUR.',
        r'and costs are expressed in reference USD. The scPower EUR reference prices were converted using the 2021 annual-average rate of USD 1.1827 per EUR, reported by Deutsche Bundesbank~\cite{Bundesbank2022FX}; no inflation adjustment was applied. Both cost coefficients were multiplied by the same factor, leaving the minimizing design and all equal-cost comparisons unchanged.')
    methods=methods.replace('the largest feasible\ncell allocation, the largest feasible depth allocation, and the log-cell\nmidpoint of this same cost contour. These three comparators share the planned cost of the selected design.',
        'the largest cell allocation (More cells) and the largest depth allocation (Deeper) within the same frozen depth-search bounds. Both comparators share the planned cost of the selected design.')
    methods+='\n'+r'''\paragraph{Multimetric comparison.}
The six descriptive comparisons in Figure~\ref{fig51}D use the same ten
sampling repeats. DE recovery and strict effect NRMSE use the fixed 502
associations. NRMSE is the square root of the sum of squared log-fold-change
errors divided by the sum of squared Full-reference log-fold changes;
it is reported only when all reference effects are estimable.
Abundance, IFN-effect, and IFN-correlation errors are mean absolute deviations
from the paired Full reference, averaged over three, two, and two prespecified
endpoints, respectively. Abundance errors are expressed in percentage points.
These cross-design clinical-effect comparisons use the previously computed
fixed-Full-donor precision weights; clinical panels E/F retain their original
first-repeat views. Information deviation is
$100\,\mathrm{mean}_m|I_m/I_{m,\mathrm{Full}}-1|$ over the four observed
information modes, without clipping ratios above one. It is distinct from
the ceiling-normalized predicted information requirements. All endpoint-level
results and fixed-pilot disease-score AUCs are supplied separately.
'''
    assert 'reference EUR' not in methods and 'log-cell\nmidpoint' not in methods
    (OUT/'Methods_USD.tex').write_text(methods)
    results=(TABLE_SOURCE/'Results_current_designs.tex').read_text()
    for old,new in [('EUR 16,527.94',f'USD {primary.cost_USD:,.2f}'),
        ('EUR 10,405.55',f'USD {primary.prep_cost_USD:,.2f}'),('EUR 6,122.39',f'USD {primary.sequencing_cost_USD:,.2f}')]:
        results=results.replace(old,new)
    results=results.replace(r', 76.6 $\pm$ 1.8\% for middle allocation,','')
    results=results.replace('depth-first allocation','Deeper allocation').replace('cells-first allocation','More cells allocation')
    assert 'middle' not in results.lower() and 'EUR' not in results
    (OUT/'Results_USD.tex').write_text(results)
    s=pd.read_csv(OUT/'TABLE_S4_MAIN_DESIGNS_TEN_REPEATS.csv').set_index('strategy')
    lines=[r'\begin{table}[htbp]\centering\small',
        r'\caption{The selected SLE design and two allocations at the same planned reference cost. Costs are USD for 256 donors, converted at USD 1.1827 per EUR (2021 annual average); recovery is mean and SD across ten repeats of 502 fixed associations.}',
        r'\label{tab:sle-cost-designs}\begin{tabular}{lrrrrrr}\hline',
        r'Design & Cells/donor & Pairs/cell & Preparation & Sequencing & Total & Recovery (\%) \\\hline']
    for name in original.ORDER:
        row=s.loc[name]
        lines.append(f'{name} & {row.S_cells_per_donor:,.0f} & {row.R_read_pairs_per_cell:,.0f} & {row.prep_cost_USD:,.0f} & {row.sequencing_cost_USD:,.0f} & {row.cost_USD:,.0f} & '+
            f'${100*row.recovery_mean:.1f}\\pm{100*row.recovery_SD:.1f}$ '+r'\\')
    lines.append(r'\hline\end{tabular}\end{table}')
    (OUT/'Table_S4_USD.tex').write_text('\n'.join(lines)+'\n')
    bib=(TABLE_SOURCE/'cost_references.bib').read_text()+r'''
@misc{Bundesbank2022FX,
  author={{Deutsche Bundesbank}},
  title={Exchange rate statistics, March 2022},
  year={2022},
  note={15 March 2022, p. 26; 2021 annual-average USD/EUR rate: 1.1827},
  url={'''+URL+r'''}
}
'''
    (OUT/'cost_references.bib').write_text(bib)
    # Keep the current metric definitions and qualifications, updating cost
    # statements from original unrounded values instead of rounded text.
    readme=(SOURCE/'README.md').read_text()
    for amount in [16527.93646992685,10405.546666666669,6122.389803260188,
        7992.320000000001,8535.616469926854,15996.586666666668,531.3498032601824]:
        old=f'€{amount:,.2f}'
        readme=readme.replace(old,f'US${amount*FX:,.2f}')
    readme=readme.replace('€16,527.93647',f'US${primary.cost_USD:,.5f}')
    for n in [8,12,20,24,28]:readme=readme.replace(f'€{n}k',f'US${n*FX:.1f}k')
    readme=readme.replace('kEUR','kUSD').replace('price coefficients,','relative price coefficients,')
    readme=readme.replace('Values printed in the plot are kUSD.', 'Values printed in the plot are thousands of USD.')
    assert '€' not in readme
    intro=f'''# Current SLE results in USD

All monetary amounts and coefficients are converted at **1 EUR = 1.1827 USD**, the 2021 annual average reported by Deutsche Bundesbank (15 March 2022, p. 26). The value is cross-checked against the ECB annual-average data series (rounded to four decimal places); its source CSV is saved in provenance/. This publication-year reference conversion is not a current US procurement quote and includes no inflation adjustment.

Current files: figures/Figure_5_SLE_USD.pdf, figures/Figure_5_SLE_USD.png, pptx/Figure_5_SLE_USD_editable_panels.pptx, Results_USD.tex, Methods_USD.tex, Figure_5_caption.tex, Table_S4_USD.tex. The supplementary clinical/information/resource plots are unchanged. Cost/requirement-grid/price-sensitivity CSVs and the cost model use explicit USD column names. Historical EUR deliverables remain in their original directories.

Selected design: **871 cells/donor; 8,022.8216 read pairs/cell**. Total planned reference cost: **US${primary.cost_USD:,.2f}**, preparation **US${primary.prep_cost_USD:,.2f}**, sequencing **US${primary.sequencing_cost_USD:,.2f}**. Coefficients: a = {A:.12g} USD/effective cell; b = {B:.12g} USD/read pair. Multiplying the entire objective by a positive constant leaves the optimum, same-budget comparisons, cost fractions and all biological results unchanged.

'''
    (OUT/'README.md').write_text(intro+readme)

def audit_and_package(d):
    usd=pd.read_csv(OUT/'THREE_DESIGNS_AND_PREDICTED_RETENTION.csv')
    for c in MODEL_COLUMNS:np.testing.assert_allclose(usd[c],d[c],rtol=0,atol=0)
    np.testing.assert_allclose(usd.cost_USD,d.cost_EUR*FX,atol=1e-10)
    np.testing.assert_allclose(usd.cost_USD,256*usd.S_cells_per_donor*(A+B*usd.R_read_pairs_per_cell),atol=1e-8)
    np.testing.assert_allclose(B/A,original.plot.B/original.plot.A,rtol=1e-14)
    for p in SOURCE.glob('*.csv'):
        frame=pd.read_csv(p)
        if not any(c.endswith('_EUR') for c in frame):assert sha(p)==sha(OUT/p.name)
    old_contour=pd.read_csv(SOURCE/'figures/PANEL_C_COST_CONTOURS.csv')
    new_contour=pd.read_csv(FIG/'PANEL_C_COST_CONTOURS.csv')
    np.testing.assert_allclose(new_contour[['S','R']],old_contour[['S','R']],rtol=0,atol=0)
    np.testing.assert_allclose(new_contour.cost_USD,old_contour.cost_EUR*FX,rtol=1e-14)
    frontier=pd.read_csv(OUT/'MAIN_FEASIBLE_COST_FRONTIER.csv')
    assert int(frontier.loc[frontier.cost_USD.idxmin(),'S'])==871
    for p in [*OUT.glob('*.csv'),*FIG.glob('*.csv')]:
        assert not any(c.endswith('_EUR') for c in pd.read_csv(p,nrows=0).columns)
    for name in ['A_workflow','B_retention_surfaces','E_abundance_IFN','F_IFN_associations','G_recovery']:
        assert sha(FIG/f'Panel_{name}.pdf')==sha(SOURCE/'figures'/f'Panel_{name}.pdf')
    text=subprocess.check_output(['pdftotext',str(FIG/'Figure_5_SLE_USD.pdf'),'-'],text=True)
    assert '€' not in text and 'kEUR' not in text and '19,548' in text and 'kUSD' in text
    for p in [OUT/'Results_USD.tex',OUT/'Table_S4_USD.tex']:
        assert '€' not in p.read_text() and 'Costs are EUR' not in p.read_text()
    check=OUT/'manuscript_check';check.mkdir(exist_ok=True)
    (check/'check.tex').write_text(r'''\documentclass[10pt]{article}
\usepackage[margin=22mm]{geometry}
\usepackage[utf8]{inputenc}\usepackage{amsmath,graphicx}
\begin{document}
\input{../Methods_USD.tex}\input{../Results_USD.tex}
\input{../Table_S4_USD.tex}\clearpage\setcounter{figure}{4}
\begin{figure}[p]\centering\includegraphics[width=.65\linewidth]{../figures/Figure_5_SLE_USD.pdf}
\input{../Figure_5_caption.tex}\label{fig51}\end{figure}\clearpage
\begin{thebibliography}{9}
\bibitem{Schmid2021} Schmid et al., Nature Communications (2021).
\bibitem{Perez2022} Perez et al., Science (2022).
\bibitem{Bundesbank2022FX} Deutsche Bundesbank, Exchange rate statistics, March 2022, p. 26.
\end{thebibliography}\end{document}
''')
    for i in range(2):
        result=subprocess.run(['pdflatex','-interaction=nonstopmode','-halt-on-error','check.tex'],cwd=check,capture_output=True,text=True)
        (check/f'pass_{i}.log').write_text(result.stdout+result.stderr)
        assert result.returncode==0,result.stdout[-2000:]
    assert 'undefined' not in (check/'check.log').read_text().lower()
    record=dict(status='PASS',currency='USD',FX_USD_per_EUR=FX,
        cost_model_only_rescaled=True,model_designs_sampling_statistics_changed=False,
        biological_source_tables_byte_identical=True,information_boundaries_and_cost_contour_coordinates_unchanged=True,
        original_minimum_integer_cells=871,minimum_integer_cells_USD=871,
        n_main_strategies=3,n_repeats=10,n_main_metric_families=6,
        common_planned_cost_USD=float(usd.cost_USD.iloc[0]),
        unchanged_panels=['A','B','E','F','G'],ppt_independent_panels=7,ppt_editable_labels=7,
        original_EUR_version_preserved=str(SOURCE),Methods_Results_caption_Table_S4_compile='PASS',
        main_PDF_sha256=sha(FIG/'Figure_5_SLE_USD.pdf'))
    (OUT/'AUDIT_USD.json').write_text(json.dumps(record,indent=2)+'\n')
    shutil.copy2(__file__,OUT/Path(__file__).name)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix not in ['.zip','.log','.aux']
        and p.name!='DELIVERY_SHA256.json']
    (OUT/'DELIVERY_SHA256.json').write_text(json.dumps({str(p.relative_to(OUT)):sha(p) for p in files},indent=2)+'\n')
    with ZipFile(OUT/'SLE_USD_publication_package.zip','w',ZIP_DEFLATED) as z:
        for p in files:z.write(p,str(p.relative_to(OUT)))
        z.write(OUT/'DELIVERY_SHA256.json','DELIVERY_SHA256.json')
    with ZipFile(OUT/'SLE_USD_publication_package.zip') as z:
        assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
        manifest=json.loads(z.read('DELIVERY_SHA256.json'))
        for name,digest in manifest.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    print(json.dumps(record,indent=2),flush=True)

def main():
    OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
    d=source_and_tables();figures(d);documents(d);audit_and_package(d)

if __name__=='__main__':main()
