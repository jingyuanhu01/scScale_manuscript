from pathlib import Path
import sys
W=Path(__file__).parent;src=(W.parent/'pilot_covariance_1977/pipeline.py').read_text().split('p=argparse.ArgumentParser')[0];src=src.replace("(ds.field('plate')=='plate6')&","ds.field('plate').isin(['plate6','plate14'])&");ns={};exec(src,ns);ns['W']=W;ns['extract'](int(sys.argv[1]))
