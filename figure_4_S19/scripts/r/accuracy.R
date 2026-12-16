data=read.csv('accuracy.csv')
stopifnot(nrow(data)==630,!anyDuplicated(data[c('pair','n','seed')]))
fits=list();obs=list()
for (key in c('cell','family_balanced','cell_balanced','tissue','tissue_balanced','disease','disease_balanced','non_normal')) {
 for (pair in unique(data$pair)) {
  z=data[data$pair==pair,]
  stopifnot(length(unique(z$n))==14,all(table(z$n,z$seed)==1))
  f=scscale_empirical_fit(z,axis='cell',mi_col=key,weighting='equal')
  stopifnot(f$diagnostics$convergence==0)
  cf=coef(f);a=f$calibration
  ok=f$diagnostics$B_boundary=='none' && cf[2]>0 && cf[1]<=100 && min(a$I_fitted)>=0
  fits[[length(fits)+1]]=data.frame(pair,metric=key,first=a$I_mean[1],observed_12_8M=a$I_mean[14],sd_12_8M=sd(z[z$n==12800000,key]),ceiling_pct=if(ok) cf[1] else NA,C=cf[2],B=cf[3],boundary=f$diagnostics$B_boundary,r2=f$metrics$r_squared,rmse=f$metrics$rmse)
  obs[[length(obs)+1]]=data.frame(pair,metric=key,n=a$x,mean_pct=a$I_mean,sd_pct=sqrt(3*a$I_variance),fitted_pct=a$I_fitted)
 }
}
s=do.call(rbind,fits)
write.csv(s,'ceilings.csv',row.names=FALSE);write.csv(do.call(rbind,obs),'means.csv',row.names=FALSE)
print(s[s$metric=='disease',1:6],row.names=FALSE)
print(table(s$metric,s$boundary))
