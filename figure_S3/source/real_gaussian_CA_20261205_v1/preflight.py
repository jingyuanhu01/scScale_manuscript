from run_gaussian import *
r=np.random.default_rng(20261206)
x=r.normal(size=(37,19));w=r.normal(size=x.shape);y=r.normal(size=(37,4));q=basis(y)
for v in [0,.2,3.]:
 c=combined(x.T@x,w.T@w,x.T@w,x.sum(0),w.sum(0),len(x),v)
 assert np.max(abs(c-np.cov(x+np.sqrt(v)*w,rowvar=False)))<1e-12
 z=x[:,:3];a=analytic_score(z,q,0);s,_=score(basis(z),q);assert abs(a-s)<1e-12
print('PASS: covariance accumulation exact; zero-noise analytic score equals existing Gaussian CCA score.')
